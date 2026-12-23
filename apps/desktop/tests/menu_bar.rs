//! The system's own menu bar, renamed while it is up.
//!
//! AppKit takes menus from the main thread alone, and the test harness runs
//! tests on others, so this program has a `main` of its own. It answers the
//! listing `cargo nextest` asks for. The menu bar is this process's: a program
//! that never becomes the active app shows none, so nothing on the screen
//! changes. It also asks which side a window's buttons are at, of a window
//! that is never put up, in a process of its own for each way a Mac may run.

// Clippy knows a test by the harness this one goes without.
#![allow(clippy::expect_used, clippy::panic, clippy::print_stdout)]

const NAME: &str = "the_menu_bar_is_renamed_in_place";

/// The argument a process is started with to tell where the buttons are.
#[cfg(target_os = "macos")]
const BUTTONS: &str = "tell-where-the-buttons-are";

fn main() {
    let asked: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(target_os = "macos")]
    if asked.first().is_some_and(|first| first == BUTTONS) {
        buttons::tell();
        return;
    }
    let has = |flag: &str| asked.iter().any(|argument| argument == flag);
    if has("--list") {
        if cfg!(target_os = "macos") && !has("--ignored") {
            println!("{NAME}: test");
        }
        return;
    }
    let filtered = asked
        .iter()
        .filter(|argument| !argument.starts_with('-'))
        .any(|name| !NAME.contains(name.as_str()));
    #[cfg(not(target_os = "macos"))]
    let _ = filtered;
    #[cfg(target_os = "macos")]
    if !filtered && !has("--ignored") {
        renamed_in_place::run();
        buttons::run();
        println!("test {NAME} ... ok");
    }
}

#[cfg(target_os = "macos")]
mod buttons {
    use cutlass_platform_apple::window_buttons_at_right;
    use objc2_app_kit::{
        NSApplication, NSView, NSViewController, NSWindow, NSWindowButton, NSWindowStyleMask,
    };
    use objc2_foundation::{MainThreadMarker, NSSize};

    /// Prints what the call says, and where AppKit really has the button.
    pub fn tell() {
        let main = MainThreadMarker::new().expect("the main thread");
        let _app = NSApplication::sharedApplication(main);
        let before = window_buttons_at_right();
        // Never ordered in, so it is not on the screen.
        let content = NSViewController::new(main);
        content.setView(&NSView::new(main));
        let window = NSWindow::windowWithContentViewController(&content);
        window.setStyleMask(NSWindowStyleMask::Titled | NSWindowStyleMask::Closable);
        window.setContentSize(NSSize::new(900.0, 600.0));
        let close = window
            .standardWindowButton(NSWindowButton::CloseButton)
            .expect("a close button");
        let seen = close.convertRect_toView(close.bounds(), None).origin.x > 450.0;
        println!("{before:?} {:?} {seen}", window_buttons_at_right());
    }

    pub fn run() {
        let told = |system: &[&str]| {
            let this = std::env::current_exe().expect("this program");
            let done = std::process::Command::new(this)
                .arg(super::BUTTONS)
                .args(system)
                .output()
                .expect("it runs");
            String::from_utf8_lossy(&done.stdout).trim().to_owned()
        };
        // The defaults that turn the windows of any app over.
        let arabic = ["-AppleTextDirection", "YES"];
        let turned = ["-NSForceRightToLeftWritingDirection", "YES"];
        assert_eq!(told(&[]), "None Some(false) false");
        assert_eq!(told(&[arabic, turned].concat()), "None Some(true) true");
    }
}

#[cfg(target_os = "macos")]
mod renamed_in_place {
    use cutlass::menubar::{MENUS, Native};
    use cutlass_i18n::{Language, set_current};
    use objc2_app_kit::{NSApplication, NSMenu, NSMenuItem};
    use objc2_foundation::MainThreadMarker;

    /// One row of the menu bar, as AppKit has it.
    #[derive(Clone, Debug, PartialEq)]
    struct Row {
        /// Where the item is in memory: it is the same one after a rename.
        item: *const NSMenuItem,
        submenu: Option<*const NSMenu>,
        words: String,
        /// The title of the menu the row opens, which is what the bar draws.
        opens: Option<String>,
        keys: String,
        held: usize,
        enabled: bool,
    }

    fn rows(menu: &NSMenu, into: &mut Vec<Row>) {
        for item in menu.itemArray() {
            let submenu = item.submenu();
            into.push(Row {
                item: &*item,
                submenu: submenu.as_deref().map(std::ptr::from_ref),
                words: item.title().to_string(),
                opens: submenu.as_ref().map(|menu| menu.title().to_string()),
                keys: item.keyEquivalent().to_string(),
                held: item.keyEquivalentModifierMask().0,
                enabled: item.isEnabled(),
            });
            if let Some(submenu) = submenu {
                rows(&submenu, into);
            }
        }
    }

    fn up() -> Vec<Row> {
        let main = MainThreadMarker::new().expect("the main thread");
        let bar = NSApplication::sharedApplication(main)
            .mainMenu()
            .expect("the menu bar is up");
        let mut found = Vec::new();
        rows(&bar, &mut found);
        found
    }

    /// The rows without their words: what must outlive a rename.
    fn unnamed(rows: &[Row]) -> Vec<Row> {
        rows.iter()
            .map(|row| Row {
                words: String::new(),
                opens: None,
                ..row.clone()
            })
            .collect()
    }

    fn language(tag: &str) -> Language {
        Language::from_tag(tag).expect(tag)
    }

    fn default_keys(action: &str) -> &'static str {
        cutlass_settings::default_keys(action).unwrap_or("")
    }

    fn keys_of(rows: &[Row], words: &str) -> (String, usize) {
        let row = rows.iter().find(|row| row.words == words).expect(words);
        (row.keys.clone(), row.held)
    }

    pub fn run() {
        let mut bar = Native::install(|| {}).expect("a menu bar on the main thread");
        assert!(bar.shows_keys(), "every menu leaves its keys to the window");
        bar.show_keys(default_keys);
        // An item greyed from outside must stay so.
        let main = MainThreadMarker::new().expect("the main thread");
        let edit = NSApplication::sharedApplication(main)
            .mainMenu()
            .and_then(|menu| menu.itemAtIndex(2))
            .and_then(|item| item.submenu())
            .expect("the Edit menu");
        let greyed = edit.itemAtIndex(0).expect("its first item");
        greyed.setEnabled(false);

        let english = up();
        let words: Vec<&str> = english
            .iter()
            .map(|row| row.words.as_str())
            .filter(|words| !words.is_empty())
            .collect();
        let mut expected = vec![
            "Cutlass",
            "About Cutlass",
            "Settings…",
            "Services",
            "Hide Cutlass",
            "Hide Others",
            "Show All",
            "Quit Cutlass",
        ];
        for menu in MENUS {
            expected.push(menu.title.text());
            expected.extend(menu.items.iter().flatten().map(|item| item.label.text()));
        }
        expected.extend(["Window", "Minimize", "Toggle Full Screen"]);
        assert_eq!(words, expected);
        let undo = keys_of(&english, "Undo");
        assert_eq!(undo.0, "z");
        assert_ne!(undo.1, 0, "with Command");
        assert!(
            english
                .iter()
                .any(|row| !row.enabled && row.words == "Select tool")
        );

        for round in 0..2 {
            set_current(language("en-XA"));
            bar.rename();
            let stretched = up();
            assert_eq!(unnamed(&stretched), unnamed(&english), "round {round}");
            for (row, was) in stretched.iter().zip(&english) {
                // A separator has no words, and the app's name is a name.
                if was.words.is_empty() || was.words == "Cutlass" {
                    assert_eq!(row.words, was.words);
                    continue;
                }
                assert!(
                    row.words.starts_with('[') && row.words.ends_with(']'),
                    "{} still says {}",
                    was.words,
                    row.words
                );
                if let Some(opens) = &row.opens {
                    assert_eq!(*opens, row.words, "the bar draws the menu's own title");
                }
            }
            assert!(bar.shows_keys(), "the menus are found by their new titles");
            // Keys bound anew while the names are other ones still land.
            bar.show_keys(|action| match action {
                "undo" => "primary+u",
                action => default_keys(action),
            });
            let at = english.iter().position(|row| row.words == "Undo");
            assert_eq!(up()[at.expect("Undo")].keys, "u");
            bar.show_keys(default_keys);

            set_current(language("en"));
            bar.rename();
            assert_eq!(up(), english, "round {round}: English is back");
        }
        assert!(bar.take().is_empty(), "renaming chooses nothing");
    }
}
