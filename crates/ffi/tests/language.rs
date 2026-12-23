//! The phones' calls for the app's words. They take turns, since the
//! language is the whole process's.

#![cfg(test)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use cutlass_ffi::{TextArg, TextValue, languages, set_language, text, texts};

static TURN: Mutex<()> = Mutex::new(());

/// This test's turn, begun and left in English.
struct Turn {
    _held: MutexGuard<'static, ()>,
}

impl Turn {
    fn new() -> Self {
        let turn = Self {
            _held: TURN.lock().unwrap_or_else(PoisonError::into_inner),
        };
        set_language("en", &[]);
        turn
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        set_language("en", &[]);
    }
}

fn following(system: &[&str]) -> &'static str {
    let system: Vec<String> = system.iter().map(|tag| (*tag).to_owned()).collect();
    set_language("", &system).tag
}

fn arg(name: &str, value: TextValue) -> TextArg {
    TextArg {
        name: name.to_owned(),
        value,
    }
}

#[test]
fn the_list_has_every_language_by_its_own_name_and_direction() {
    let _turn = Turn::new();
    let listed = |languages: Vec<cutlass_ffi::PhoneLanguage>| -> Vec<(&str, &str, bool)> {
        languages
            .into_iter()
            .map(|one| (one.tag, one.name, one.right_to_left))
            .collect()
    };
    let all = listed(languages());
    assert_eq!(all.first(), Some(&("en", "English", false)));
    for known in [
        ("ar", "العربية", true),
        ("ja", "日本語", false),
        ("pt-BR", "Português (Brasil)", false),
        ("zh-CN", "简体中文", false),
        ("zh-TW", "繁體中文", false),
    ] {
        assert!(all.contains(&known), "no {known:?} in {all:?}");
    }
    assert_eq!(all.len(), cutlass_i18n::languages().len());
    // The names are the same whatever the app is shown in.
    set_language("ar", &[]);
    assert_eq!(listed(languages()), all);
}

#[test]
fn an_empty_setting_follows_the_phone() {
    let _turn = Turn::new();
    // As iOS and Android write them.
    for (system, tag) in [
        (&["ar-EG", "en-EG"][..], "ar"),
        (&["zh-Hant-HK"], "zh-TW"),
        (&["zh-Hans-SG"], "zh-CN"),
        (&["pt-PT"], "pt-BR"),
        (&["in-ID"], "id"),
        (&["nl-NL", "de-AT"], "de"),
        (&["nl-NL"], "en"),
        (&[], "en"),
    ] {
        assert_eq!(following(system), tag, "{system:?}");
    }
}

#[test]
fn a_setting_comes_before_the_phone_and_its_words_show_at_once() {
    let _turn = Turn::new();
    let save = || text("menu-save", &[]);
    let english = save();
    let german = set_language("DE", &["ja-JP".to_owned()]);
    assert_eq!((german.tag, german.name), ("de", "Deutsch"));
    assert_eq!(save(), "Sichern");
    let arabic = set_language("ar", &[]);
    assert!(arabic.right_to_left);
    assert_ne!(save(), "Sichern");
    // The threads that draw share the language.
    let elsewhere = std::thread::spawn(|| text("menu-save", &[]));
    assert_eq!(elsewhere.join().ok(), Some(save()));
    set_language("en", &[]);
    assert_eq!(save(), english);
}

#[test]
fn an_unknown_language_follows_the_phone() {
    let _turn = Turn::new();
    for unknown in ["tlh", "xx-Future", "no such tag \u{0}", "-", " "] {
        let system = ["ja-JP".to_owned()];
        assert_eq!(set_language(unknown, &system).tag, "ja", "{unknown}");
        assert_eq!(set_language(unknown, &[]).tag, "en", "{unknown}");
    }
}

#[test]
fn a_number_picks_the_plural_and_words_are_put_in() {
    let _turn = Turn::new();
    let clips = |count: TextValue| text("sample-clips", &[arg("count", count)]);
    assert_eq!(clips(TextValue::Whole(1)), "1 clip");
    assert_eq!(clips(TextValue::Whole(0)), "0 clips");
    assert_eq!(clips(TextValue::Whole(2)), "2 clips");
    assert_eq!(clips(TextValue::Decimal(1.5)), "1.5 clips");
    set_language("de", &[]);
    let note = text(
        "settings-speech-note",
        &[
            arg("about", TextValue::Words(String::new())),
            arg("size", TextValue::Decimal(2.5)),
            arg("license", TextValue::Words("MIT".to_owned())),
        ],
    );
    assert!(note.contains("2,5"), "{note}");
    set_language("en", &[]);
    let name = TextValue::Words("a { $b } \u{1f3ac}.mp4".to_owned());
    assert_eq!(
        text("sample-saved", &[arg("name", name)]),
        "Saved a { $b } \u{1f3ac}.mp4",
        "a name is never read as a message"
    );
    // A real message with a variable, in a language that wraps a name.
    let system = |tag: &str| {
        set_language(tag, &[]);
        let language = TextValue::Words("Deutsch".to_owned());
        text("settings-language-system", &[arg("language", language)])
    };
    assert_eq!(system("en"), "Follow the system (Deutsch)");
    let arabic = system("ar");
    assert!(arabic.contains("\u{2068}Deutsch\u{2069}"), "{arabic}");
}

#[test]
fn what_a_shell_gets_wrong_still_shows_words() {
    let _turn = Turn::new();
    for tag in ["en", "ja"] {
        set_language(tag, &[]);
        assert_eq!(text("menu-no-such-thing", &[]), "No such thing", "{tag}");
        assert_eq!(text("", &[]), "Missing text");
        assert_eq!(text("sample-saved", &[]), "Saved {$name}");
        let extra = [arg("other", TextValue::Whole(3))];
        assert_eq!(text("sample-plain", &extra), "Nothing to see here");
        for number in [f64::NAN, f64::INFINITY, f64::MAX, -0.0] {
            let count = [arg("count", TextValue::Decimal(number))];
            assert!(!text("sample-clips", &count).is_empty());
        }
        for number in [i64::MIN, i64::MAX] {
            let count = [arg("count", TextValue::Whole(number))];
            assert!(!text("sample-clips", &count).is_empty());
        }
    }
}

#[test]
fn a_screen_takes_its_words_in_one_call_in_its_order() {
    let _turn = Turn::new();
    set_language("de", &[]);
    let ids = [
        "menu-save",
        "menu-no-such-thing",
        "sample-plain.tooltip",
        "menu-save",
    ]
    .map(str::to_owned);
    assert_eq!(
        texts(&ids),
        [
            "Sichern",
            "No such thing",
            "A longer line about it",
            "Sichern"
        ]
    );
    assert!(texts(&[]).is_empty());
}
