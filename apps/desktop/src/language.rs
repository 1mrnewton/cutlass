//! The language the window is shown in: the one the settings name, or the
//! system's.
//!
//! Only the window calls this. `cutlass mcp` and the command line never do,
//! so their answers, and every log line, stay English.

use std::sync::OnceLock;

use cutlass_i18n::Language;

use crate::ui_fonts;

/// The languages the system is set to, the preferred one first. They are
/// read once: a system that changes its language asks for a restart itself.
pub(crate) fn preferred() -> &'static [String] {
    static PREFERRED: OnceLock<Vec<String>> = OnceLock::new();
    PREFERRED.get_or_init(|| sys_locale::get_locales().collect())
}

/// The language shown while the setting follows the system. It is one the
/// computer has a font for: nobody asked for a window of boxes.
#[must_use]
pub fn system() -> Language {
    static SYSTEM: OnceLock<Language> = OnceLock::new();
    *SYSTEM.get_or_init(|| {
        shown_among(preferred(), |language| {
            // The fonts are only looked through for a language that needs them.
            ui_fonts::draws_itself(language) || ui_fonts::draws(language, &crate::face::installed())
        })
    })
}

/// The first language of the list `preferred` that the app has and that
/// `drawn` says can be shown; English when there is none.
fn shown_among(preferred: &[String], drawn: impl Fn(Language) -> bool) -> Language {
    (0..preferred.len())
        .map(|from| cutlass_i18n::choose("", &preferred[from..]))
        .find(|language| drawn(*language))
        .unwrap_or_else(|| cutlass_i18n::choose("", &[]))
}

/// The language a setting names, or `None` while it follows the system: it
/// is empty, or names a language this version does not have.
#[must_use]
pub fn chosen(setting: &str) -> Option<Language> {
    Language::from_tag(setting)
}

/// Keeps the window in the language of the settings.
#[derive(Debug, Default)]
pub struct Follower {
    /// The setting as it was last followed; `None` before the first time.
    followed: Option<String>,
}

impl Follower {
    /// Show the window in the language `setting` asks for from here on, and
    /// draw it again when that changes it. Call it before anything of a
    /// frame is drawn, so no frame mixes two languages.
    ///
    /// The answer is the new language when it changed. What keeps words
    /// outside the frame, as the system's menu bar does, takes them anew then.
    pub fn follow(&mut self, setting: &str, ctx: &egui::Context) -> Option<Language> {
        if self.follows(setting) {
            return None;
        }
        self.followed = Some(setting.to_owned());
        let language = match chosen(setting) {
            Some(_) => cutlass_i18n::choose(setting, &[]),
            None => system(),
        };
        if language == cutlass_i18n::current() {
            return None;
        }
        cutlass_i18n::set_current(language);
        cutlass_logger::info!("the window is shown in {}", language.tag());
        ctx.request_repaint();
        Some(language)
    }

    /// Whether `setting` is the one followed. After a frame that changed it,
    /// it is not, and another frame is due.
    #[must_use]
    pub fn follows(&self, setting: &str) -> bool {
        self.followed.as_deref() == Some(setting)
    }
}

#[cfg(test)]
mod tests {
    use super::shown_among;

    #[test]
    fn the_systems_first_language_that_can_be_drawn_is_shown() {
        let system = |tags: &[&str], no_font: &[&str]| {
            let tags: Vec<String> = tags.iter().map(|tag| (*tag).to_owned()).collect();
            shown_among(&tags, |language| !no_font.contains(&language.tag())).tag()
        };
        assert_eq!(system(&["ja-JP", "de-DE"], &[]), "ja");
        assert_eq!(system(&["ja-JP", "de-DE"], &["ja"]), "de");
        assert_eq!(system(&["xx", "ja-JP", "zh-HK"], &["ja"]), "zh-TW");
        assert_eq!(system(&["ja-JP"], &["ja"]), "en");
        assert_eq!(system(&[], &[]), "en");
    }
}
