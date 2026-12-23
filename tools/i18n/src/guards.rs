//! What keeps new words out of the code and every message in use: on the
//! app's own tree, and that each guard fails when it should.

#![allow(clippy::unwrap_used)]

use std::fs;
use std::path::Path;

use crate::code::Code;
use crate::literals::{self, Lists};
use crate::tests::{Temporary, own_tree};
use crate::uses;

const VIEW: &str = "apps/desktop/src/view.rs";

/// Runs `check` or `literals`, which must fail and say all of these.
fn fails(folder: &Temporary, arguments: &[&str], expected: &[&str]) {
    let (result, out) = folder.run(arguments);
    assert_eq!(result, Ok(false), "{out}");
    for line in expected {
        assert!(out.contains(line), "{line}\n---\n{out}");
    }
}

fn list(folder: &Temporary, name: &str) -> String {
    fs::read_to_string(folder.places.repo.join("tools/i18n/literals").join(name)).unwrap()
}

#[test]
fn the_apps_messages_and_its_code_agree() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let code = Code::open(&repo).unwrap();
    // An empty tree would agree with anything.
    assert!(code.desktop.len() > 50, "{}", code.desktop.len());
    let problems = uses::check(&own_tree(), &code);
    let problems: Vec<String> = problems.iter().map(ToString::to_string).collect();
    assert!(
        problems.is_empty(),
        "cargo run -p i18n -- check\n{}",
        problems.join("\n")
    );
    let lists = Lists::open(&repo.join("tools/i18n/literals")).unwrap();
    let errors = literals::check(&code, &lists);
    assert!(
        errors.is_empty(),
        "cargo run -p i18n -- literals\n{}",
        errors.join("\n")
    );
}

/// macOS shows its own dialogs in the app's language only when the bundle
/// declares it.
#[cfg(target_os = "macos")]
#[test]
fn the_mac_bundle_declares_every_language() {
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
    let code = "import macos_bundle\n\
                plist = macos_bundle.info_plist('test')\n\
                print(plist.get('CFBundleDevelopmentRegion'))\n\
                print('\\n'.join(plist.get('CFBundleLocalizations', [])))";
    let done = std::process::Command::new("python3")
        .args(["-B", "-c", code])
        .current_dir(scripts)
        .output()
        .unwrap();
    let told = String::from_utf8(done.stdout).unwrap();
    let mut expected = vec!["en"];
    let languages = cutlass_i18n::languages().iter();
    expected.extend(languages.map(|language| language.tag()));
    let said: Vec<&str> = told.lines().collect();
    assert_eq!(said, expected, "{}", String::from_utf8_lossy(&done.stderr));
}

#[test]
fn a_message_that_english_lacks_fails() {
    let folder = Temporary::new();
    folder.code(
        VIEW,
        "use cutlass_i18n::{t, text};\nfn f() {\n    t!(\"menu-saev\");\n    \
         text(\"settings-title\");\n    t!(\"menu-save.title\");\n    \
         Label::Id(\"menu-gone\");\n}\ncutlass_i18n::keys!(\"action-\", \"menu-other\");\n",
    );
    fails(
        &folder,
        &["check"],
        &[
            "apps/desktop/src/view.rs:3: menu-saev is not an English message: \
             add it to crates/i18n/locales/en/menu.ftl",
            "view.rs:4: settings-title is not an English message: \
             add it to crates/i18n/locales/en/settings.ftl",
            "view.rs:5: menu-save.title has no .title in English",
            "view.rs:6: menu-gone is not",
            "view.rs:8: action- is declared, but no English message starts with it",
            "view.rs:8: menu-other is not",
        ],
    );
}

#[test]
fn a_message_that_nothing_uses_fails() {
    let folder = Temporary::new();
    folder.code("apps/desktop/src/lib.rs", "");
    folder.code(
        VIEW,
        "fn f() { t!(\"menu-save\"); t!(\"menu-moved\", name = a, to = b); }\n\
         keys!(\"menu-export\");\n#[cfg(test)] fn g() { t!(\"menu-clips\", count = 1); }\n",
    );
    fails(
        &folder,
        &["check"],
        &["menu.ftl:5: menu-clips is not used by any code"],
    );
    let (_, out) = folder.run(&["check"]);
    assert!(out.contains(": 1 errors, "), "{out}");
    // The start of ids made at run time counts for all of them.
    folder.code("apps/desktop/src/lib.rs", "keys!(\"menu-cl\", \"menu-\");");
    fails(&folder, &["check"], &["menu-cl is not an English message"]);
    folder.code("apps/desktop/src/lib.rs", "keys!(\"menu-\");");
    folder.well(&["check"]);
}

#[test]
fn variables_that_do_not_match_the_message_fail() {
    let folder = Temporary::new();
    folder.code(
        VIEW,
        "use cutlass_i18n::text;\nfn f() {\n    t!(\"menu-clips\", clips = 1);\n    \
         t!(\"menu-moved\", name = x);\n    t!(\"menu-save\", name = x);\n    \
         t!(\"menu-export\");\n    text(\"menu-clips\");\n}\n",
    );
    fails(
        &folder,
        &["check"],
        &[
            "view.rs:3: menu-clips is not given $count\n",
            "view.rs:3: menu-clips is given $clips, which it does not use\n",
            "view.rs:4: menu-moved is not given $to\n",
            "view.rs:5: menu-save is given $name, which it does not use\n",
            "view.rs:6: menu-export is not given $format\n",
            "view.rs:7: menu-clips needs $count: only t! can give a variable\n",
        ],
    );
    folder.code(
        VIEW,
        "fn f() { t!(\"menu-moved\", to = f(a, b), name = x,); t!(\"menu-save.tooltip\"); }",
    );
    folder.well(&["check"]);
}

#[test]
fn the_other_crates_that_use_the_messages_are_read() {
    let folder = Temporary::new();
    let code = "fn f() { t!(\"menu-gone\"); ui.label(\"Not the desktop's\"); }";
    for name in ["ffi", "codecs/one", "other", "i18n"] {
        folder.code(&format!("crates/{name}/src/lib.rs"), code);
    }
    let uses = "[dependencies]\ncutlass-i18n = { path = \"../i18n\" }\n";
    folder.code("crates/ffi/Cargo.toml", uses);
    folder.code("crates/codecs/one/Cargo.toml", uses);
    folder.code("crates/other/Cargo.toml", "[dependencies]\n");
    folder.code(
        "crates/i18n/Cargo.toml",
        "[package]\nname = \"cutlass-i18n\"\n",
    );
    fails(
        &folder,
        &["check"],
        &[
            "crates/ffi/src/lib.rs:1: menu-gone",
            "crates/codecs/one/src/lib.rs:1: menu-gone",
        ],
    );
    let (_, out) = folder.run(&["check"]);
    assert!(out.contains(": 2 errors, "), "{out}");
}

#[test]
fn new_words_in_the_code_fail_until_they_are_a_message() {
    let folder = Temporary::new();
    let old = "fn f() {\n    ui.label(\"Old words\");\n}\n";
    folder.code(VIEW, old);
    fails(
        &folder,
        &["literals"],
        &["view.rs:2: \"Old words\" is new text in the code"],
    );
    // Only the job that combines branches may add to the lists.
    let (_, out) = folder.run(&["literals", "--shrink"]);
    assert!(
        out.starts_with("0 added to the lists, 0 removed\n"),
        "{out}"
    );
    fails(&folder, &["literals"], &["Old words"]);
    let out = folder.well(&["literals", "--after-merge"]);
    assert!(
        out.starts_with("1 added to the lists, 0 removed\n"),
        "{out}"
    );
    folder.well(&["check"]);

    let new = "fn f() {\n    ui.label(\"Old words\");\n    ui.label(\"Brand new words\");\n}\n";
    folder.code(VIEW, new);
    let advice = "apps/desktop/src/view.rs:3: \"Brand new words\" is new text in the code: add it \
                  to crates/i18n/locales/en and ask for it with t!, or write \
                  \"// i18n: not shown: \" and the reason";
    fails(&folder, &["literals"], &[advice]);
    fails(&folder, &["check"], &[advice]);
    let (_, out) = folder.run(&["literals", "--shrink"]);
    assert!(out.contains("Brand new words"), "{out}");
    assert_eq!(list(&folder, "view.txt"), "Old words\n");

    // A second one of a listed literal is new as well.
    folder.code(VIEW, &new.replace("Brand new", "Old"));
    fails(
        &folder,
        &["literals"],
        &["view.rs:2, 3: \"Old words\" is written 2 times, and 1 of them are old"],
    );
    // So is one that another file has.
    folder.code(VIEW, old);
    folder.code("apps/desktop/src/view/mask.rs", old);
    fails(
        &folder,
        &["literals"],
        &["view/mask.rs:2: \"Old words\" is new"],
    );
}

#[test]
fn words_that_are_gone_fail_until_the_list_is_shrunk() {
    let folder = Temporary::new();
    folder.code(
        VIEW,
        "const A: [&str; 5] = [\"Two\", \"One\", \"Two\", \" ends \", \"a\\nline \\\\ é\"];",
    );
    folder.code("apps/desktop/src/view/mask.rs", "const A: &str = \"Mask\";");
    folder.well(&["literals", "--after-merge"]);
    assert_eq!(
        list(&folder, "view.txt"),
        "\" ends \"\nOne\nTwo\nTwo\na\\nline \\\\ é\n"
    );
    assert_eq!(list(&folder, "view/mask.txt"), "Mask\n");

    folder.code(VIEW, "const A: [&str; 2] = [\"Two\", \"One\"];");
    fs::remove_file(folder.places.repo.join("apps/desktop/src/view/mask.rs")).unwrap();
    fails(
        &folder,
        &["check"],
        &[
            "view.rs: \"Two\" is gone from the code, so take it off the list: \
             cargo run -p i18n -- literals --shrink",
            "view.rs: \"\" ends \"\" is gone",
            "view/mask.rs: \"Mask\" is gone",
        ],
    );
    let out = folder.well(&["literals", "--shrink"]);
    assert!(
        out.starts_with("0 added to the lists, 4 removed\n"),
        "{out}"
    );
    assert_eq!(list(&folder, "view.txt"), "One\nTwo\n");
    let lists = folder.places.repo.join("tools/i18n/literals");
    assert!(!lists.join("view/mask.txt").exists());
    folder.well(&["check"]);
}

#[test]
fn a_list_that_a_merge_left_out_of_order_is_put_right() {
    let folder = Temporary::new();
    folder.code(VIEW, "const A: [&str; 2] = [\"Two\", \"One\"];");
    folder.code("tools/i18n/literals/view.txt", "Two\r\nOne\r\n");
    fails(&folder, &["literals"], &["view.txt: is not in order"]);
    let out = folder.well(&["literals", "--shrink"]);
    assert!(
        out.starts_with("0 added to the lists, 0 removed\n"),
        "{out}"
    );
    assert_eq!(list(&folder, "view.txt"), "One\nTwo\n");
}

#[test]
fn an_exemption_needs_a_reason() {
    let folder = Temporary::new();
    folder.code(
        VIEW,
        "// i18n: not shown\nconst A: &str = \"Ubuntu Light\";\n",
    );
    fails(
        &folder,
        &["check"],
        &[
            "view.rs:1: say why after",
            "view.rs:2: \"Ubuntu Light\" is new",
        ],
    );
    folder.code(
        VIEW,
        "// i18n: not shown: a font's name\nconst A: &str = \"Ubuntu Light\";\n",
    );
    folder.well(&["check"]);
}

#[test]
fn the_files_of_test_modules_are_not_read() {
    let folder = Temporary::new();
    let words = "fn f() { ui.label(\"Some words\"); t!(\"menu-gone\"); }";
    folder.code(VIEW, "#[cfg(test)]\nmod tests;\nmod mask;\n");
    folder.code("apps/desktop/src/view/tests.rs", words);
    folder.code("apps/desktop/src/view/tests/more.rs", words);
    folder.well(&["check"]);
    folder.code("apps/desktop/src/view/mask.rs", words);
    fails(
        &folder,
        &["check"],
        &["view/mask.rs:1: menu-gone", "Some words"],
    );
}

#[test]
fn code_that_cannot_be_read_stops_the_check() {
    let folder = Temporary::new();
    folder.code(VIEW, "fn f() {\n");
    let error = folder.run(&["check"]).0.unwrap_err();
    assert!(error.contains("apps/desktop/src/view.rs:"), "{error}");
    // Nor does it pass because there is no code to look at.
    fs::remove_dir_all(folder.places.repo.join("apps")).unwrap();
    assert!(folder.run(&["check"]).0.is_err());
    assert!(folder.run(&["literals", "--shrink"]).0.is_err());
    assert!(folder.run(&["literals", "--add"]).0.is_err());
}
