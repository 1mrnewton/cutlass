#![allow(clippy::unwrap_used, clippy::panic)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use fluent_syntax::parser;

use crate::pattern::{Message, fingerprint};
use crate::tree::{Area, Tree};
use crate::{Places, check, plurals, run};

const MENU: &str = "\
# Menu item. Saves the open project.
menu-save = Save
    .tooltip = Save the project
# Under a bin's name. $count is how many clips are in it.
menu-clips =
    { $count ->
        [one] { $count } clip
       *[other] { $count } clips
    }
# Menu item. Opens the export window. $format is the file format.
menu-export = Export { $format } as **MP4**… (⌘E)
# Shown when a clip is moved. $name is the clip. $to is where it went.
menu-moved =
    { $to ->
        [start] Moved { $name } to the start
       *[end] Moved { $name } to the end
    }
";

const LANGUAGE: &str = "\
# The language's name in the language itself.
language-name = English
# ltr or rtl.
language-direction = ltr
# A point or a comma.
language-decimal = .
";

/// The Arabic for all of [`MENU`].
const ARABIC: &str = "\
menu-save = حفظ
    .tooltip = حفظ المشروع
menu-clips =
    { $count ->
        [zero] لا مقاطع
        [one] مقطع واحد
        [two] مقطعان
        [few] { $count } مقاطع
        [many] { $count } مقطعًا
       *[other] { $count } مقطع
    }
menu-export = تصدير { $format } بصيغة **MP4**… (⌘E)
menu-moved =
    { $to ->
        [start] نُقل { $name } إلى البداية
       *[end] نُقل { $name } إلى النهاية
    }
";

/// Folders of a test's own, removed after it.
pub(crate) struct Temporary {
    root: PathBuf,
    pub(crate) places: Places,
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl Temporary {
    /// English and an Arabic that only names itself.
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("cutlass-i18n-{}-{next}", std::process::id()));
        let places = Places {
            locales: root.join("locales"),
            made: root.join("made"),
            repo: root.join("repo"),
        };
        let folder = Self { root, places };
        folder.code(
            "apps/desktop/src/lib.rs",
            "cutlass_i18n::keys!(\"menu-\");\n",
        );
        folder.put("en/language.ftl", LANGUAGE);
        folder.put("en/menu.ftl", MENU);
        folder.put(
            "en/sample.ftl",
            "# Only for tests.\nsample-plain = Nothing\n",
        );
        folder.put(
            "ar/language.ftl",
            "language-name = العربية\nlanguage-direction = rtl\nlanguage-decimal = .\n",
        );
        folder
    }

    pub(crate) fn put(&self, path: &str, text: &str) {
        Self::write(&self.places.locales.join(path), text);
    }

    /// Writes a file of the made-up repository.
    pub(crate) fn code(&self, path: &str, text: &str) {
        Self::write(&self.places.repo.join(path), text);
    }

    fn write(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn get(&self, path: &str) -> String {
        fs::read_to_string(self.places.locales.join(path)).unwrap()
    }

    pub(crate) fn run(&self, arguments: &[&str]) -> (Result<bool, String>, String) {
        let arguments: Vec<String> = arguments.iter().map(|one| (*one).to_owned()).collect();
        let mut out = String::new();
        let result = run(&arguments, &self.places, &mut out);
        (result, out)
    }

    /// Runs a command that must go well.
    pub(crate) fn well(&self, arguments: &[&str]) -> String {
        let (result, out) = self.run(arguments);
        assert_eq!(result, Ok(true), "{arguments:?}: {out}");
        out
    }

    fn sheet(&self, name: &str, text: &str) -> String {
        let path = self.root.join(name);
        fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_owned()
    }

    /// Applies an Arabic sheet that must go well.
    fn fill(&self, text: &str) -> String {
        let sheet = self.sheet("ar.ftl", text);
        self.well(&["apply", &sheet])
    }

    /// Applies an Arabic sheet that must be refused, and gives the lines
    /// without the file's name. Nothing may have changed.
    fn refused(&self, text: &str) -> Vec<String> {
        let sheet = self.sheet("ar.ftl", text);
        let before = self.everything();
        let (result, out) = self.run(&["apply", &sheet]);
        assert_eq!(result, Ok(false), "{out}");
        assert_eq!(self.everything(), before, "a refused sheet wrote something");
        out.lines()
            .map(|line| {
                let line = line.strip_prefix(&sheet).unwrap();
                line.trim_start_matches(':').to_owned()
            })
            .collect()
    }

    /// Every file under the locales, hidden ones too.
    fn everything(&self) -> Vec<(PathBuf, String)> {
        let mut all = Vec::new();
        for folder in fs::read_dir(&self.places.locales).unwrap() {
            for file in fs::read_dir(folder.unwrap().path()).unwrap() {
                let path = file.unwrap().path();
                let text = fs::read_to_string(&path).unwrap();
                all.push((path, text));
            }
        }
        all.sort();
        all
    }
}

fn message(text: &str) -> Message {
    let area = Area::read("menu", Path::new("menu.ftl"), text);
    assert!(area.faults.is_empty(), "{:?}", area.faults);
    area.entries.into_iter().next().unwrap().message
}

fn forms_of(tag: &str) -> Vec<&'static str> {
    let forms = plurals::forms(&tag.parse().unwrap());
    forms.iter().map(|form| form.name).collect()
}

/// `ARABIC` with one thing changed.
fn arabic_with(old: &str, new: &str) -> String {
    assert!(ARABIC.contains(old), "{old}");
    ARABIC.replacen(old, new, 1)
}

/// The app's own languages.
pub(crate) fn own_tree() -> Tree {
    let locales = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/i18n/locales");
    Tree::open(&locales).unwrap()
}

#[test]
fn the_apps_own_translations_are_sound() {
    let report = check::check(&own_tree());
    let errors: Vec<String> = report.errors.iter().map(ToString::to_string).collect();
    assert!(
        errors.is_empty(),
        "cargo run -p i18n -- check\n{}",
        errors.join("\n")
    );
}

#[test]
fn each_language_needs_its_own_plural_forms() {
    assert_eq!(forms_of("en"), ["one", "other"]);
    assert_eq!(
        forms_of("ar"),
        ["zero", "one", "two", "few", "many", "other"]
    );
    assert_eq!(forms_of("ru"), ["one", "few", "many", "other"]);
    for tag in ["ja", "ko", "zh-CN", "zh-TW", "id"] {
        assert_eq!(forms_of(tag), ["other"], "{tag}");
    }
    assert_eq!(forms_of("pt-BR"), ["one", "other"]);
    // Fluent counts like English in a language it has no rules for.
    assert_eq!(forms_of("tlh"), ["one", "other"]);
    let russian = plurals::forms(&"ru".parse().unwrap());
    assert_eq!(
        plurals::listed(&russian),
        "one (1, 21, 31), few (2, 3, 4), many (0, 5, 6), other (0.5)"
    );
    assert!(russian.iter().all(|form| !form.single));
    let single: Vec<&str> = plurals::forms(&"ar".parse().unwrap())
        .iter()
        .filter(|form| form.single)
        .map(|form| form.name)
        .collect();
    assert_eq!(single, ["zero", "one", "two"]);
}

#[test]
fn a_fingerprint_follows_the_words_and_nothing_else() {
    let one = fingerprint(&message("menu-save = Save\n    .tooltip = Now"));
    // Kept in files: if this changes, every translation turns stale.
    assert_eq!(fingerprint(&message("menu-save = Save")), "87ba3e77");
    for same in [
        "# A note.\nmenu-save = Save\n    .tooltip = Now",
        "menu-save   =    Save   \n  .tooltip   = Now  ",
        "menu-save =\n        Save\n    .tooltip = Now",
        "menu-save = Save\r\n    .tooltip = Now\r\n",
    ] {
        assert_eq!(fingerprint(&message(same)), one, "{same}");
    }
    for other in [
        "menu-save = Save",
        "menu-save = save\n    .tooltip = Now",
        "menu-save = Save\n    .tooltip = Now!",
        "menu-save = Save\n    .title = Now",
        "menu-save = Save .tooltip = Now",
        "menu-save = Save { $x }\n    .tooltip = Now",
    ] {
        assert_ne!(fingerprint(&message(other)), one, "{other}");
    }
    let choice = |text: &str| fingerprint(&message(&format!("menu-x = {{ $n ->\n{text}\n }}")));
    assert_ne!(
        choice(" [one] a\n *[other] b"),
        choice(" *[one] a\n [other] b")
    );
}

#[test]
fn a_sheet_goes_out_comes_back_and_is_filed() {
    let folder = Temporary::new();
    folder.put(
        "en/glossary.txt",
        "clip = A piece of media\nbin = A folder\n",
    );
    folder.put("ar/glossary.txt", "clip = مقطع\n");
    let out = folder.well(&["todo", "--lang", "ar"]);
    assert!(out.starts_with("ar: 5 to translate in "), "{out}");
    let path = folder.places.sheet("ar");
    let sheet = fs::read_to_string(&path).unwrap();
    // The glossary's word is asked for as well, and is left out for now.
    let sheet = sheet.replace("glossary-bin = ____\n", "");
    assert!(parser::parse(sheet.as_str()).is_ok(), "{sheet}");
    for expected in [
        "### Language: ar\n### العربية\n",
        "# Menu item. Saves the open project.\n#\n# English:\n#     menu-save = Save\n\
         #         .tooltip = Save the project\n# en: ",
        "\nmenu-save = ____\n    .tooltip = ____\n",
        "# Variables: $count\n# Plural forms of $count: zero (0), one (1), two (2), \
         few (3, 4, 5), many (11, 12, 13), other (100, 101, 102)\n\
         # Glossary:\n#     clip = مقطع\n# en: ",
        "\n        [many] ____\n       *[other] ____\n",
        "# Variables: $name, $to\n",
        "\n        [start] ____\n       *[end] ____\n",
    ] {
        assert!(sheet.contains(expected), "{expected}\n---\n{sheet}");
    }
    assert!(!sheet.contains("sample"), "{sheet}");

    // As a person would: the words go where the blanks are.
    let mut words = [
        "حفظ",
        "حفظ المشروع",
        "لا مقاطع",
        "مقطع واحد",
        "مقطعان",
        "{ $count } مقاطع",
        "{ $count } مقطعًا",
        "{ $count } مقطع",
        "تصدير { $format } بصيغة **MP4**… (⌘E)",
        "نُقل { $name } إلى البداية",
        "نُقل { $name } إلى النهاية",
    ]
    .into_iter();
    let filled: Vec<String> = sheet
        .lines()
        .map(|line| match line.strip_suffix("____") {
            Some(start) if !line.starts_with('#') => format!("{start}{}", words.next().unwrap()),
            _ => line.to_owned(),
        })
        .collect();
    assert_eq!(words.next(), None);
    fs::write(&path, filled.join("\n")).unwrap();
    let path = path.to_str().unwrap();
    let out = folder.well(&["apply", path]);
    assert!(
        out.contains("ar 4 written, 0 already there, 0 left blank"),
        "{out}"
    );

    let tree = Tree::open(&folder.places.locales).unwrap();
    let report = check::check(&tree);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        report.warnings,
        ["ar: glossary terms with no word yet (todo asks for them): bin"]
    );
    let filed = folder.get("ar/menu.ftl");
    let save = fingerprint(&tree.english.area("menu").unwrap().entries[0].message);
    assert!(
        filed.starts_with(&format!(
            "# en: {save}\nmenu-save = حفظ\n    .tooltip = حفظ المشروع\n\n# en: "
        )),
        "{filed}"
    );
    // Applying it again changes nothing, and there is nothing left to do.
    let out = folder.well(&["apply", path]);
    assert!(out.contains("0 written, 4 already there"), "{out}");
    assert_eq!(folder.get("ar/menu.ftl"), filed);
    folder.put("ar/glossary.txt", "clip = مقطع\nbin = حاوية\n");
    assert_eq!(folder.well(&["todo"]), "ar: nothing to do\n");
    assert!(!Path::new(path).exists(), "the finished sheet stays behind");
}

#[test]
fn the_whole_arabic_is_accepted_without_the_sheets_comments() {
    let folder = Temporary::new();
    let out = folder.fill(ARABIC);
    assert!(out.contains("4 written"), "{out}");
    assert!(folder.well(&["check"]).contains("0 errors, 0 warnings"));
}

#[test]
fn apply_says_the_line_and_the_fault_of_each_refusal() {
    let folder = Temporary::new();
    let long = "بصيغة **MP4**… (⌘E)";
    for (sheet, expected) in [
        (
            "menu-svae = حفظ\n".to_owned(),
            "1: menu-svae is not a message: English has no such id",
        ),
        (
            "sample-plain = لا شيء\n".to_owned(),
            "1: sample-plain is only for tests and is not translated",
        ),
        (
            arabic_with("{ $format }", ""),
            "12: menu-export lost the variable $format",
        ),
        (
            arabic_with("{ $format }", "{ $fromat }"),
            "12: menu-export uses $fromat, which is not in the English: it has $format",
        ),
        (
            arabic_with("= حفظ\n", "= حفظ { $name }\n"),
            "1: menu-save uses $name, and the English has no variables",
        ),
        (
            arabic_with("[few] { $count } مقاطع", "[few] مقاطع"),
            "3: menu-clips lost the variable $count in [few]",
        ),
        (
            arabic_with("        [few] { $count } مقاطع\n", ""),
            "3: menu-clips lacks the plural form of $count: few (3, 4, 5)",
        ),
        (
            "menu-clips = { $count } مقطع\n".to_owned(),
            "1: menu-clips lacks the plural forms of $count: zero (0), one (1), two (2), \
             few (3, 4, 5), many (11, 12, 13), other (100, 101, 102)",
        ),
        (
            arabic_with("[few]", "[one]"),
            "3: menu-clips has [one] of $count twice",
        ),
        (
            arabic_with("[start]", "[begin]"),
            "13: menu-moved lacks the case [start] of $to",
        ),
        (
            "menu-moved = نُقل { $name }\n".to_owned(),
            "1: menu-moved does not choose on $to, as the English does with [start] [end]",
        ),
        (
            arabic_with(long, "بصيغة MP4… (⌘E)"),
            "12: menu-export must keep ** as it is: the English has it twice, this not at all",
        ),
        (
            arabic_with(long, "بصيغة <b>**MP4**… (⌘E)"),
            "12: menu-export has <b>, which is not in the English",
        ),
        (
            arabic_with(long, "بصيغة **إم بي 4**… (⌘E)"),
            "12: menu-export must keep the file format MP4 as it is",
        ),
        (
            arabic_with(long, "بصيغة **MP4**… (E)"),
            "12: menu-export must keep ⌘E as it is: the English has it once, this not at all",
        ),
        (
            arabic_with(long, "بصيغة **MP4**… (⌘G)"),
            "12: menu-export must keep ⌘E as it is: the English has it once, this not at all",
        ),
        (
            arabic_with(long, "بصيغة **MP4** (⌘E)"),
            "12: menu-export lost the …",
        ),
        (
            arabic_with(long, "بصيغة **MP4**... (⌘E)"),
            "12: menu-export has three full stops where the English has one …",
        ),
        ("menu-save =\n".to_owned(), "1: menu-save is empty"),
        (
            "menu-save = { \"\" }\n    .tooltip = حفظ\n".to_owned(),
            "1: menu-save is empty",
        ),
        (
            arabic_with("[few] { $count } مقاطع", "[few] { \" \" }"),
            "3: menu-clips is empty in [few]",
        ),
        (
            arabic_with("[few] { $count } مقاطع", "[few]"),
            "8: menu-clips has a form with no words",
        ),
        (
            "menu-save = حفظ\n    .tooltip =\n".to_owned(),
            "2: menu-save its .tooltip is empty",
        ),
        (
            "menu-save = حفظ\n".to_owned(),
            "1: menu-save its .tooltip is missing",
        ),
        (
            "menu-save = حفظ\n    .tooltip = حفظ\n    .title = حفظ\n".to_owned(),
            "3: menu-save its .title is not in the English",
        ),
        (
            arabic_with("= حفظ\n", "= حفظ\u{7}\n"),
            "1: menu-save has the control character U+0007, which does not show",
        ),
        (
            arabic_with("حفظ المشروع", "حفظ{ \"\\u202E\" }"),
            "2: menu-save its .tooltip has the control character U+202E, which does not show",
        ),
        (
            arabic_with("حفظ المشروع", "____"),
            "2: menu-save its .tooltip still has ____ to fill in",
        ),
        (
            format!("{ARABIC}\n{ARABIC}"),
            "19: menu-save is in the sheet twice, first on line 1",
        ),
        (
            arabic_with("= حفظ\n", "= { menu-export }\n"),
            "1: menu-save { menu-export } is another message, which may be missing: \
             write the words out",
        ),
        (
            arabic_with("= حفظ\n", "= { UPPER($count) }\n"),
            "1: menu-save the app has no function UPPER()",
        ),
        (
            arabic_with("{ $format }", "{ $format"),
            "12: menu-export cannot be read: Expected a token starting with \"}\"",
        ),
    ] {
        let lines = folder.refused(&sheet);
        assert_eq!(lines.first().map(String::as_str), Some(expected), "{sheet}");
        assert!(
            lines.last().unwrap().contains("refused, nothing written"),
            "{lines:?}"
        );
    }
}

#[test]
fn every_fault_of_a_sheet_is_told_at_once() {
    let folder = Temporary::new();
    let sheet = arabic_with("{ $format }", "").replacen("حفظ المشروع", "{ $x }", 1);
    let lines = folder.refused(&sheet);
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(lines[2].ends_with("2 to put right"), "{lines:?}");
}

#[test]
fn a_sheet_for_no_known_language_is_refused() {
    let folder = Temporary::new();
    for (name, text, expected) in [
        ("words.ftl", "menu-save = x\n", "does not say its language"),
        (
            "words.ftl",
            "### Language: xx\n\nmenu-save = x\n",
            "there is no xx to translate to",
        ),
        (
            "ar.ftl",
            "### Language: ../en\n\nmenu-save = x\n",
            "there is no ../en to translate to",
        ),
        (
            "ar.ftl",
            "### Language: en\n\nmenu-save = x\n",
            "there is no en to translate to",
        ),
    ] {
        let sheet = folder.sheet(name, text);
        let (result, out) = folder.run(&["apply", &sheet]);
        assert_eq!(result, Ok(false));
        assert!(out.contains(expected), "{out}");
    }
    let gone = folder.root.join("gone.ftl");
    let (result, out) = folder.run(&["apply", gone.to_str().unwrap()]);
    assert_eq!(result, Ok(false), "{out}");
}

#[test]
fn one_refused_sheet_does_not_stop_the_others() {
    let folder = Temporary::new();
    folder.put(
        "de/language.ftl",
        "language-name = Deutsch\nlanguage-direction = ltr\nlanguage-decimal = ,\n",
    );
    let bad = folder.sheet("ar.ftl", "menu-save = حفظ\n");
    let good = folder.sheet(
        "de.ftl",
        "menu-save = Sichern\n    .tooltip = Projekt sichern\n",
    );
    let (result, out) = folder.run(&["apply", &bad, &good]);
    assert_eq!(result, Ok(false));
    assert!(out.contains("de 1 written"), "{out}");
    assert!(folder.get("de/menu.ftl").contains("Sichern"));
    assert!(!folder.places.locales.join("ar/menu.ftl").exists());
}

#[test]
fn a_changed_english_makes_a_translation_stale_and_a_changed_note_does_not() {
    let folder = Temporary::new();
    folder.fill(ARABIC);
    folder.put(
        "en/menu.ftl",
        &MENU.replace("Saves the open project", "It saves"),
    );
    assert!(folder.well(&["check"]).contains("0 errors, 0 warnings"));
    assert_eq!(folder.well(&["todo"]), "ar: nothing to do\n");

    folder.put(
        "en/menu.ftl",
        &MENU.replace("Save the project", "Save it all"),
    );
    let out = folder.well(&["check"]);
    assert!(
        out.contains("warning: ar: 1 of 4 translated from other English than today's: menu-save\n"),
        "{out}"
    );
    let sheet = folder.well(&["todo", "--lang", "ar", "--out", "-"]);
    assert!(
        sheet.contains(
            "# The English has changed. This was the translation of what it said:\n\
             #     menu-save = حفظ\n#         .tooltip = حفظ المشروع\n# en: "
        ),
        "{sheet}"
    );
    assert!(!sheet.contains("menu-clips"), "{sheet}");
    // The same words can be right for the new English. They are then current.
    folder.fill("menu-save = حفظ\n    .tooltip = حفظ المشروع\n");
    assert!(folder.well(&["check"]).contains("0 warnings"));
}

#[test]
fn a_sheet_made_before_the_english_changed_files_the_rest() {
    let folder = Temporary::new();
    let sheet = folder.well(&["todo", "--lang", "ar", "--out", "-"]);
    let sheet = sheet
        .replace("menu-save = ____", "menu-save = حفظ")
        .replace(".tooltip = ____", ".tooltip = حفظ")
        .replace(
            "menu-export = ____",
            "menu-export = { $format } **MP4**… ⌘E",
        );
    folder.put(
        "en/menu.ftl",
        &MENU.replace("Save the project", "Save it all"),
    );
    let out = folder.fill(&sheet);
    assert!(out.contains("1 written"), "{out}");
    assert!(
        out.contains("the English has changed") && out.contains(": menu-save\n"),
        "{out}"
    );
    assert!(!folder.get("ar/menu.ftl").contains("menu-save"));
}

#[test]
fn what_is_left_blank_is_skipped() {
    let folder = Temporary::new();
    let sheet = folder.well(&["todo", "--lang", "ar", "--out", "-"]);
    let out = folder.fill(&sheet);
    assert!(out.contains("0 written, 0 already there, 4 left"), "{out}");
    assert!(!folder.places.locales.join("ar/menu.ftl").exists());

    let sheet = sheet
        .replace("menu-save = ____", "menu-save = حفظ")
        .replace(".tooltip = ____", ".tooltip = حفظ");
    let out = folder.fill(&sheet);
    assert!(out.contains("1 written, 0 already there, 3 left"), "{out}");
    let out = folder.well(&["check"]);
    assert!(
        out.contains("ar: 3 of 4 not translated: menu-clips, menu-export, menu-moved\n"),
        "{out}"
    );
}

#[test]
fn files_keep_the_english_order_and_what_people_wrote_in_them() {
    let folder = Temporary::new();
    let tree = Tree::open(&folder.places.locales).unwrap();
    let export = fingerprint(&tree.english.areas[1].entry("menu-export").unwrap().message);
    folder.put(
        "ar/menu.ftl",
        &format!(
            "## Checked by a native speaker.\n\nmenu-gone = قديم\n\n\
             # A remark that stays.\n# en: {export}\n\
             menu-export = تصدير {{ $format }} **MP4**… (⌘E)\n",
        ),
    );
    let out = folder.fill("menu-save = حفظ\n    .tooltip = حفظ\n");
    assert!(
        out.contains("dropped, as English no longer has them: menu-gone"),
        "{out}"
    );
    let filed = folder.get("ar/menu.ftl");
    assert!(
        filed.starts_with("### Checked by a native speaker.\n\n# en: "),
        "{filed}"
    );
    assert!(
        filed.find("menu-save") < filed.find("menu-export"),
        "{filed}"
    );
    assert!(
        filed.contains(&format!(
            "# A remark that stays.\n# en: {export}\nmenu-export"
        )),
        "{filed}"
    );
    assert!(!filed.contains("menu-gone"), "{filed}");
    let out = folder.well(&["check"]);
    assert!(out.contains("2 of 4 not translated: menu-clips, menu-moved"));
}

#[test]
fn tidy_takes_out_what_english_no_longer_has_and_nothing_else() {
    let folder = Temporary::new();
    let export = "# A remark that stays.\n# en: 00000000\n\
                  menu-export = تصدير { $format } **MP4**… (⌘E)\n";
    folder.put("ar/menu.ftl", &format!("menu-gone = قديم\n\n{export}"));
    // The whole area is gone from English.
    folder.put("ar/trial.ftl", "trial-name = تجربة\n");
    folder.put("en/glossary.txt", "clip = A piece of media\n");
    folder.put("ar/glossary.txt", "clip = مقطع\n");
    let facts = folder.get("ar/language.ftl");

    let out = folder.well(&["tidy"]);
    assert_eq!(out, "ar: 2 dropped: menu-gone, trial-name\n");
    // A translation of older English is still asked for and still shown.
    assert_eq!(folder.get("ar/menu.ftl"), export);
    assert!(!folder.places.locales.join("ar/trial.ftl").exists());
    assert_eq!(folder.get("ar/language.ftl"), facts);
    assert_eq!(folder.get("ar/glossary.txt"), "clip = مقطع\n");
    assert!(!folder.well(&["check"]).contains("unused"));

    let before = folder.everything();
    assert_eq!(folder.well(&["tidy"]), "nothing to drop\n");
    assert_eq!(folder.everything(), before);

    // What cannot be read would be lost, so a damaged language stays.
    folder.put("ar/menu.ftl", "menu-gone = قديم\nmenu-export = { $\n");
    let before = folder.everything();
    let (result, _) = folder.run(&["tidy"]);
    assert!(result.unwrap_err().contains("must be put right first"));
    assert_eq!(folder.everything(), before);
}

#[test]
fn tidy_takes_out_the_glossary_terms_english_no_longer_has() {
    let folder = Temporary::new();
    folder.fill(ARABIC);
    folder.put(
        "en/glossary.txt",
        "clip = A piece of media\nLUT = A table\n",
    );
    let kept = "# Words = and why.\n\nclip = مقطع\n";
    folder.put(
        "ar/glossary.txt",
        &format!("Slip = انزلاق\n{kept}blend mode = مزج\nlut = جدول"),
    );
    let words = folder.get("ar/menu.ftl");
    let gone = "ar: glossary terms that English does not have (tidy takes them out): \
                Slip, blend mode\n";
    assert!(folder.well(&["check"]).contains(gone));

    assert_eq!(
        folder.well(&["tidy"]),
        "ar: 2 glossary terms dropped: Slip, blend mode\n"
    );
    assert_eq!(folder.get("ar/glossary.txt"), format!("{kept}lut = جدول"));
    assert_eq!(folder.get("ar/menu.ftl"), words);
    assert!(folder.well(&["check"]).contains("0 errors, 0 warnings"));
    assert_eq!(folder.well(&["tidy"]), "nothing to drop\n");

    // An English line that cannot be read is not a term that is gone.
    folder.put("en/glossary.txt", "clip A piece of media\n");
    let before = folder.everything();
    let (result, _) = folder.run(&["tidy"]);
    assert!(result.unwrap_err().contains("glossary.txt:1: clip A piece"));
    assert_eq!(folder.everything(), before);
}

#[test]
fn a_changed_shortcut_or_file_ending_is_refused() {
    let folder = Temporary::new();
    folder.put(
        "en/menu.ftl",
        "# Tooltip.\nmenu-keys = Press ⌘S for a .mp4 or .cube file\n",
    );
    for (keys, ending, other, kept) in [
        ("⌘G", ".mp4", ".cube", "⌘S as it is"),
        ("⌘", ".mp4", ".cube", "⌘S as it is"),
        ("⌘S", ".avi", ".cube", "the file format mp4 as it is"),
        ("⌘S", ".mp4", ".look", "the file format .cube as it is"),
    ] {
        let sheet = format!("menu-keys = اضغط {keys} لملف {ending} أو {other}\n");
        let lines = folder.refused(&sheet);
        assert!(lines[0].contains(kept), "{sheet}: {lines:?}");
    }
    folder.fill("menu-keys = اضغط ⌘S لملف .mp4 أو .cube\n");
}

#[test]
fn a_plural_form_the_language_does_not_have_is_refused() {
    let folder = Temporary::new();
    folder.put(
        "ja/language.ftl",
        "language-name = 日本語\nlanguage-direction = ltr\nlanguage-decimal = .\n",
    );
    let sheet = |forms: &str| {
        let text = format!("menu-clips =\n    {{ $count ->\n{forms}    }}\n");
        folder.sheet("ja.ftl", &text)
    };
    let other = "       *[other] クリップ{ $count }個\n";
    let few = format!("        [few] クリップ{{ $count }}個\n{other}");
    let (result, out) = folder.run(&["apply", &sheet(&few)]);
    assert_eq!(result, Ok(false), "{out}");
    assert!(
        out.contains("has a plural form [few] of $count that this language does not have"),
        "{out}"
    );
    // A number by itself is no form: "0" may have words of its own.
    let none = format!("        [0] クリップなし\n{other}");
    folder.well(&["apply", &sheet(&none)]);

    // Nor does English have it.
    folder.put(
        "en/menu.ftl",
        "# Note. $n is a count.\nmenu-n = { $n ->\n    [one] a\n    [few] b\n   *[other] c\n }\n",
    );
    let (result, out) = folder.run(&["check"]);
    assert_eq!(result, Ok(false));
    assert!(out.contains("menu-n has a plural form [few]"), "{out}");
}

#[test]
fn text_that_would_not_read_back_is_refused() {
    let folder = Temporary::new();
    let text = "menu-save = [حفظ\n        الآن]\n    .tooltip = حفظ\n";
    let sheet = folder.sheet("ar.ftl", text);
    let (result, out) = folder.run(&["apply", &sheet]);
    assert_eq!(result, Ok(false), "{out}");
    assert!(out.contains("menu-save does not read back"), "{out}");
    assert!(!folder.places.locales.join("ar/menu.ftl").exists());
    folder.fill("menu-save = { \"[\" }حفظ\n        الآن]\n    .tooltip = حفظ\n");
}

#[test]
fn todo_does_not_write_over_words_that_are_not_applied() {
    let folder = Temporary::new();
    folder.well(&["todo"]);
    // A sheet nobody has touched is replaced.
    folder.well(&["todo"]);
    let path = folder.places.sheet("ar");
    let filled = fs::read_to_string(&path)
        .unwrap()
        .replace("menu-save = ____", "menu-save = حفظ")
        .replace(".tooltip = ____", ".tooltip = حفظ");
    fs::write(&path, &filled).unwrap();
    let (result, out) = folder.run(&["todo"]);
    assert_eq!(result, Ok(false));
    assert!(out.contains("translations that are not applied"), "{out}");
    assert_eq!(fs::read_to_string(&path).unwrap(), filled);
    folder.well(&["apply", path.to_str().unwrap()]);
    let out = folder.well(&["todo"]);
    assert!(out.starts_with("ar: 3 to translate"), "{out}");
}

#[test]
fn todo_goes_where_it_is_told() {
    let folder = Temporary::new();
    let to = folder.root.join("out");
    folder.well(&["todo", "--out", to.to_str().unwrap()]);
    assert!(to.join("ar.ftl").exists());
    let file = folder.root.join("deep/one.ftl");
    folder.well(&["todo", "--lang", "ar", "--out", file.to_str().unwrap()]);
    assert!(file.exists());
    for wrong in [
        &["todo", "--lang"][..],
        &["todo", "--lang", "xx"],
        &["todo", "--lang", "en"],
        &["todo", "--out", "-"],
        &["todo", "ar"],
        &["apply"],
        &["check", "x"],
        &["status", "--all"],
        &["fly"],
        &[],
    ] {
        assert!(folder.run(wrong).0.is_err(), "{wrong:?}");
    }
}

#[test]
fn a_new_language_starts_with_every_english_message() {
    let folder = Temporary::new();
    folder.put("en/glossary.txt", "clip = A piece of media\n");
    folder.put(
        "en/settings.ftl",
        "# A row.\nsettings-language = Language\n",
    );
    folder.code(
        "apps/desktop/src/view.rs",
        "cutlass_i18n::keys!(\"settings-\");",
    );
    let out = folder.well(&["new-language", "ru"]);
    assert!(out.contains("9 to translate in "), "{out}");
    assert_eq!(
        folder.get("ru/glossary.txt").lines().last(),
        Some("clip = ____")
    );
    let path = folder.places.sheet("ru");
    let sheet = fs::read_to_string(&path).unwrap();
    let tree = Tree::open(&folder.places.locales).unwrap();
    let read = Area::open(&path).unwrap();
    assert!(read.faults.is_empty(), "{:?}", read.faults);
    for (area, entry) in tree.english.entries() {
        let there = read.entry(entry.id()).is_some();
        assert_eq!(there, area.name != "sample", "{}", entry.id());
    }
    assert!(sheet.contains("clip has no word yet. It is: A piece of media"));
    assert!(sheet.contains("language-direction = ltr"), "{sheet}");
    let out = folder.well(&["check"]);
    assert!(out.contains("warning: ru has no words yet"), "{out}");

    // Untouched, it writes nothing; without a name, it is refused.
    let path = path.to_str().unwrap();
    folder.well(&["apply", path]);
    assert!(!folder.places.locales.join("ru/language.ftl").exists());
    let words = sheet.replace("settings-language = ____", "settings-language = Язык");
    fs::write(path, &words).unwrap();
    let (result, out) = folder.run(&["apply", path]);
    assert_eq!(result, Ok(false));
    assert!(out.contains("language-name must be filled in"), "{out}");
    fs::write(
        path,
        words.replace("language-name = ____", "language-name = Русский"),
    )
    .unwrap();
    let (result, out) = folder.run(&["apply", path]);
    assert_eq!(result, Ok(false));
    assert!(
        out.contains("language-decimal must be filled in: a point or a comma"),
        "{out}"
    );
    fs::write(
        path,
        words
            .replace("language-name = ____", "language-name = Русский")
            .replace("language-decimal = ____", "language-decimal = ,"),
    )
    .unwrap();
    folder.well(&["apply", path]);
    assert_eq!(
        folder.get("ru/language.ftl"),
        "language-name = Русский\n\nlanguage-direction = ltr\n\nlanguage-decimal = ,\n"
    );
    assert!(folder.well(&["check"]).contains("0 errors"));
    assert!(
        folder
            .well(&["status"])
            .contains("| Русский | ru | 1 of 5 | 4 | 0 | 0 |")
    );
}

#[test]
fn a_language_written_from_the_right_is_told_from_its_tag() {
    let folder = Temporary::new();
    folder.well(&["new-language", "he"]);
    let sheet = fs::read_to_string(folder.places.sheet("he")).unwrap();
    assert!(sheet.contains("language-direction = rtl"), "{sheet}");
}

#[test]
fn a_new_language_needs_a_tag_of_its_own() {
    let folder = Temporary::new();
    for wrong in ["en", "ar", "AR", "pt-br", "../x", "x", "", "und", "a/b"] {
        let before = folder.everything();
        assert!(folder.run(&["new-language", wrong]).0.is_err(), "{wrong}");
        assert_eq!(folder.everything(), before);
        assert!(!folder.places.locales.join("x").exists());
    }
}

#[test]
fn check_fails_on_what_is_broken() {
    for (path, text, expected) in [
        (
            "en/menu.ftl",
            "menu-save = Save\n",
            "menu.ftl:1: menu-save has no context note",
        ),
        (
            "en/menu.ftl",
            "# A note that is too far up.\n\n\nmenu-save = Save\n",
            "menu.ftl:4: menu-save has no context note",
        ),
        (
            "en/menu.ftl",
            "# Note.\nsettings-save = Save\n",
            "menu.ftl:2: settings-save is in menu.ftl, so its id must start with \"menu-\"",
        ),
        (
            "en/menu.ftl",
            "# Note.\nmenu-save = Save\n# Note.\nmenu-save = Keep\n",
            "menu.ftl:4: menu-save is written twice, first in menu.ftl:2",
        ),
        (
            "en/menu.ftl",
            "# Note.\nmenu-Save = Save\n",
            "menu.ftl:2: menu-Save must be in lower case",
        ),
        (
            "en/menu.ftl",
            "# Note.\nmenu-clips = { $count ->\n   *[other] { $count } clips\n}\n",
            "menu.ftl:2: menu-clips lacks the plural form of $count: one (1)",
        ),
        (
            "en/menu.ftl",
            "# Note.\nmenu-save = Save\n# Note.\nmenu-x =\n",
            "menu.ftl:4: menu-x is empty",
        ),
        (
            "en/menu.ftl",
            "# Note.\n-brand = Cutlass\n",
            "menu.ftl:2: -brand is a term",
        ),
        (
            "ar/menu.ftl",
            "menu-export = { $wrong } **MP4**… ⌘\n",
            "menu.ftl:1: menu-export uses $wrong, which is not in the English",
        ),
        (
            "ar/menu.ftl",
            "menu-export = { $format **MP4**\n",
            "menu.ftl:1: menu-export cannot be read",
        ),
        (
            "ar/settings.ftl",
            "menu-save = حفظ\n    .tooltip = حفظ\n",
            "settings.ftl:1: menu-save is in settings.ftl",
        ),
        (
            "ar/language.ftl",
            "language-name = العربية\n",
            "language.ftl:1: language-direction is missing",
        ),
        (
            "ar/language.ftl",
            "language-name = العربية\nlanguage-direction = right\n",
            "language.ftl:2: language-direction must be ltr or rtl",
        ),
        (
            "ar/language.ftl",
            "language-name = العربية\nlanguage-direction = rtl\n",
            "language.ftl:1: language-decimal is missing",
        ),
        (
            "ar/language.ftl",
            "language-name = العربية\nlanguage-direction = rtl\nlanguage-decimal = 2,5\n",
            "language.ftl:3: language-decimal must be a point or a comma",
        ),
        (
            "sw/menu.ftl",
            "menu-save = x\n    .tooltip = x\n",
            "language.ftl:1: language-name is missing",
        ),
        (
            "not a tag/menu.ftl",
            "menu-save = x\n",
            "not a tag is not a language tag",
        ),
        ("pt-br/menu.ftl", "", "pt-br must be written pt-BR"),
        (
            "ar/glossary.txt",
            "clip\n",
            "glossary.txt:1: clip is not written as \"term = words\"",
        ),
    ] {
        let folder = Temporary::new();
        folder.put(path, text);
        let (result, out) = folder.run(&["check"]);
        assert_eq!(result, Ok(false), "{text}: {out}");
        assert!(out.contains(expected), "{expected}\n---\n{out}");
    }
}

#[test]
fn a_broken_variable_in_a_current_translation_fails_the_check() {
    let folder = Temporary::new();
    folder.fill(ARABIC);
    let filed = folder.get("ar/menu.ftl");
    folder.put("ar/menu.ftl", &filed.replace("{ $format }", "{ $fromat }"));
    let (result, out) = folder.run(&["check"]);
    assert_eq!(result, Ok(false));
    assert!(out.contains("menu-export uses $fromat"), "{out}");
    // Nor is anything filed on top of a damaged file.
    folder.put("ar/menu.ftl", &filed.replace("{ $format }", "{ $format"));
    let (result, out) = folder.run(&["apply", &folder.sheet("ar.ftl", ARABIC)]);
    assert_eq!(result, Ok(false));
    assert!(
        out.contains("The language must be put right first"),
        "{out}"
    );
}

#[test]
fn a_new_or_changed_message_never_fails_the_check() {
    let folder = Temporary::new();
    folder.fill(ARABIC);
    // A new message, a renamed variable, and one that is gone.
    let changed = MENU
        .replace("$format", "$kind")
        .replace("menu-moved", "menu-went");
    folder.put("en/menu.ftl", &changed);
    let out = folder.well(&["check"]);
    for expected in [
        "ar: 1 of 4 not translated: menu-went\n",
        "ar: 1 of 4 translated from other English than today's: menu-export\n",
        "ar: 1 unused, as English no longer has them (tidy takes them out): menu-moved\n",
    ] {
        assert!(out.contains(expected), "{expected}\n---\n{out}");
    }
}

#[test]
fn a_language_with_one_form_needs_no_choice() {
    let folder = Temporary::new();
    folder.put(
        "ja/language.ftl",
        "language-name = 日本語\nlanguage-direction = ltr\nlanguage-decimal = .\n",
    );
    let sheet = folder.well(&["todo", "--lang", "ja", "--out", "-"]);
    assert!(sheet.contains("\nmenu-clips = ____\n"), "{sheet}");
    let sheet = folder.sheet("ja.ftl", "menu-clips = { $count }個のクリップ\n");
    folder.well(&["apply", &sheet]);
    let sheet = folder.sheet("ja.ftl", "menu-clips = クリップ\n");
    let (result, out) = folder.run(&["apply", &sheet]);
    assert_eq!(result, Ok(false));
    assert!(out.contains("lost the variable $count"), "{out}");
}

#[test]
fn a_number_with_words_of_its_own_and_two_counts_in_a_line() {
    let folder = Temporary::new();
    folder.put(
        "en/menu.ftl",
        "# $clips and $tracks are counts.\nmenu-sum = { $clips ->\n    [0] No clips\n    \
         [one] { $clips } clip\n   *[other] { $clips } clips\n} on { $tracks ->\n    \
         [one] { $tracks } track\n   *[other] { $tracks } tracks\n}\n",
    );
    folder.put(
        "de/language.ftl",
        "language-name = Deutsch\nlanguage-direction = ltr\nlanguage-decimal = ,\n",
    );
    folder.well(&["check"]);
    let sheet = folder.well(&["todo", "--lang", "de", "--out", "-"]);
    // Each blank takes a whole sentence.
    assert_eq!(
        sheet
            .lines()
            .filter(|line| line.ends_with("] ____"))
            .count(),
        6,
        "{sheet}"
    );
    let good = "menu-sum = { $clips ->\n    [0] Keine Clips\n    [one] Ein Clip\n   \
                *[other] { $clips } Clips\n} auf { $tracks ->\n    [one] einer Spur\n   \
                *[other] { $tracks } Spuren\n}\n";
    folder.well(&["apply", &folder.sheet("de.ftl", good)]);
    let bad = good.replace("{ $tracks } Spuren", "Spuren");
    let (result, out) = folder.run(&["apply", &folder.sheet("de.ftl", &bad)]);
    assert_eq!(result, Ok(false));
    assert!(
        out.contains("lost the variable $tracks in [0] [other]"),
        "{out}"
    );
}

#[test]
fn files_from_windows_read_the_same() {
    let folder = Temporary::new();
    folder.fill(ARABIC);
    let filed = folder.get("ar/menu.ftl").replace('\n', "\r\n");
    folder.put("ar/menu.ftl", &format!("\u{feff}{filed}"));
    folder.put("en/menu.ftl", &MENU.replace('\n', "\r\n"));
    assert!(folder.well(&["check"]).contains("0 errors, 0 warnings"));
}

#[test]
fn status_lists_what_a_release_lacks() {
    let folder = Temporary::new();
    folder.fill("menu-save = حفظ\n    .tooltip = حفظ\n");
    let table = folder.well(&["status"]);
    assert!(table.contains("| العربية | ar | 1 of 4 | 3 | 0 | 0 |"));
    assert!(!table.contains("menu-clips"), "{table}");
    folder.put("en/menu.ftl", &MENU.replace("= Save\n", "= Keep\n"));
    let list = folder.well(&["status", "--release"]);
    assert!(list.starts_with("## Translations\n\n0 of 1 languages"));
    assert!(
        list.contains("- Missing, shown in English: `menu-clips`, `menu-export`, `menu-moved`")
    );
    assert!(list.contains("- Stale, shown as they were: `menu-save`"));
    folder.fill(ARABIC);
    assert!(
        folder
            .well(&["status"])
            .contains("1 of 1 languages are complete")
    );
}

#[test]
fn pseudo_stretches_the_words_and_keeps_the_variables() {
    let folder = Temporary::new();
    folder.well(&["pseudo"]);
    let made = folder.places.made.join("pseudo");
    let text = fs::read_to_string(made.join("menu.ftl")).unwrap();
    let read = Area::read("menu", Path::new("menu.ftl"), &text);
    assert!(read.faults.is_empty(), "{text}");
    assert_eq!(read.entries.len(), 4);
    assert_eq!(read.entries[0].words().unwrap(), "[Sáávéé]");
    assert!(text.contains("{ $count } çlííps"), "{text}");
    assert!(!made.join("sample.ftl").exists());
}

#[test]
fn a_large_app_is_checked_quickly() {
    let folder = Temporary::new();
    let (mut english, mut arabic) = (String::new(), String::new());
    for number in 0..3_000 {
        english.push_str(&format!("# A row.\nmenu-row-{number} = Row {number}\n"));
        arabic.push_str(&format!("menu-row-{number} = صف {number}\n"));
    }
    folder.put("en/menu.ftl", &english);
    let start = Instant::now();
    folder.well(&["todo"]);
    folder.fill(&arabic);
    assert!(folder.well(&["check"]).contains("0 errors, 0 warnings"));
    let took = start.elapsed();
    assert!(took < Duration::from_secs(20), "{took:?}");
}

#[test]
fn commands_that_differ_may_not_read_the_same() {
    let folder = Temporary::new();
    let english = "# The clipboard's.\nmenu-cut = Cut\n\
                   # Cuts the sides off. Unlike menu-cut. Unlike most, it has a window.\n\
                   menu-crop = Crop\n";
    folder.put("en/menu.ftl", english);
    let lines = folder.refused("menu-cut = قص\nmenu-crop = قص\n");
    assert!(
        lines[0].starts_with("2: menu-crop reads the same as menu-cut"),
        "{lines:?}"
    );
    folder.fill("menu-cut = قص\nmenu-crop = اقتصاص\n");
    assert!(folder.well(&["check"]).contains("0 errors"));
    // Either of the two can bring it about, here and by hand.
    let lines = folder.refused("menu-cut = اقتصاص\n");
    assert!(
        lines[0].starts_with("1: menu-cut reads the same as menu-crop"),
        "{lines:?}"
    );
    let filed = folder.get("ar/menu.ftl");
    folder.put("ar/menu.ftl", &filed.replace("اقتصاص", "قص"));
    let (result, out) = folder.run(&["check"]);
    assert_eq!(result, Ok(false), "{out}");
    assert!(
        out.contains("menu-crop reads the same as menu-cut"),
        "{out}"
    );

    // One that waits to be translated again is not judged.
    folder.put("en/menu.ftl", &english.replace("= Crop", "= Crop it"));
    folder.well(&["check"]);
    folder.put(
        "en/menu.ftl",
        &english.replace("Unlike menu-cut", "Unlike menu-gone"),
    );
    let (_, out) = folder.run(&["check"]);
    assert!(
        out.contains("menu-crop is said to be unlike menu-gone, which is not a message"),
        "{out}"
    );
}

#[test]
fn a_new_glossary_term_goes_through_the_sheets_in_one_go() {
    let folder = Temporary::new();
    folder.fill(ARABIC);
    folder.put(
        "en/glossary.txt",
        "# Editing\n\nclip = A piece of media\nblend mode = How colours mix\nLUT = A table\n\n\
         # Files\n\nproxy = A smaller copy\n",
    );
    let kept = "# Checked by an editor.\n\nclip = مقطع\n\n# Files\n\nproxy = ____\n";
    folder.put("ar/glossary.txt", kept);
    let sheet = folder.well(&["todo", "--lang", "ar", "--out", "-"]);
    for expected in [
        "# The glossary's word for \"blend mode\": ",
        "\n# It is: How colours mix\n",
        "\nglossary-blend-mode = ____\n",
        "\nglossary-lut = ____\n",
        "\nglossary-proxy = ____\n",
    ] {
        assert!(sheet.contains(expected), "{expected}\n---\n{sheet}");
    }
    assert!(!sheet.contains("glossary-clip"), "{sheet}");
    folder.fill(&sheet);
    assert_eq!(folder.get("ar/glossary.txt"), kept, "blanks change nothing");

    let filled = sheet
        .replace("blend-mode = ____", "blend-mode = وضع المزج")
        .replace("lut = ____", "lut = LUT")
        .replace("proxy = ____", "proxy = بديل");
    // Words that are not applied are not written over.
    folder.well(&["todo"]);
    let path = folder.places.sheet("ar");
    fs::write(&path, &filled).unwrap();
    assert_eq!(folder.run(&["todo"]).0, Ok(false));
    let out = folder.well(&["apply", path.to_str().unwrap()]);
    assert!(out.contains("ar 3 written, 0 already"), "{out}");
    assert_eq!(
        folder.get("ar/glossary.txt"),
        "# Checked by an editor.\n\nclip = مقطع\nblend mode = وضع المزج\nLUT = LUT\n\n\
         # Files\n\nproxy = بديل\n"
    );
    assert!(folder.well(&["check"]).contains("0 errors, 0 warnings"));
    let out = folder.fill(&filled);
    assert!(out.contains("0 written, 3 already there"), "{out}");
    assert_eq!(folder.well(&["todo"]), "ar: nothing to do\n");
}

#[test]
fn a_glossary_word_that_is_none_is_refused() {
    let folder = Temporary::new();
    folder.put("en/glossary.txt", "clip = A piece of media\n");
    for (text, expected) in [
        ("glossary-gone = شيء\n", "glossary-gone is not a term"),
        ("glossary-clip = { $clip }\n", "must be plain words"),
        ("glossary-clip = مقطع\n    فيديو\n", "must be plain words"),
        (
            "glossary-clip = مقطع\n    .tip = فيديو\n",
            "must be plain words",
        ),
        ("glossary-clip = {\"\"}\n", "must be plain words"),
        ("glossary-clip = مقطع ____\n", "must be plain words"),
        (
            "glossary-clip = مقطع\nglossary-clip = فيديو\n",
            "2: glossary-clip is in the sheet twice",
        ),
    ] {
        let lines = folder.refused(text);
        assert!(lines[0].contains(expected), "{text}: {lines:?}");
    }
    // A language with no glossary yet gets one, and needs no name for it.
    folder.well(&["new-language", "ru"]);
    fs::remove_file(folder.places.locales.join("ru/glossary.txt")).unwrap();
    let sheet = folder.sheet("ru.ftl", "glossary-clip = клип\n");
    folder.well(&["apply", &sheet]);
    let filed = folder.get("ru/glossary.txt");
    assert!(filed.ends_with(".txt.\n\nclip = клип\n"), "{filed}");
    // The start of such an id is not free for messages.
    folder.put("en/glossary.ftl", "# Note.\nglossary-title = Glossary\n");
    let (_, out) = folder.run(&["check"]);
    assert!(out.contains("name the area otherwise"), "{out}");
}
