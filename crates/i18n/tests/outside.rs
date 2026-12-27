//! The crate as another crate sees it. One test, since the language it sets
//! is the whole process's.

use cutlass_i18n::{Language, current, keys, set_current, t};

keys!("sample-");

#[test]
fn a_language_set_here_shows_in_every_thread() {
    assert_eq!(current().tag(), "en");
    // One call site, so its remembered place is used in both languages.
    let name = || t!("language-name");
    assert_eq!(name(), "English");
    let french = Language::from_tag("fr");
    assert!(french.is_some());
    if let Some(french) = french {
        set_current(french);
    }
    assert_eq!(name(), "Français");
    let elsewhere = std::thread::spawn(|| (current().tag(), t!("language-name")));
    assert_eq!(elsewhere.join().ok(), Some(("fr", "Français")));
    let clips: String = t!("sample-clips", count = 1_usize);
    assert!(clips.contains('1'));
}
