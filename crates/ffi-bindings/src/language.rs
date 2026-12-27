//! The app's words for the phones, in the language of the setting or of the
//! phone.
//!
//! In Swift, call [`text`] from one helper of the app's own: a view with a
//! property named `text` hides this function from its own code.

/// A language the app has.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct AppLanguage {
    /// What a setting keeps, such as `pt-BR`.
    pub tag: String,
    /// Its name in the language itself, never translated.
    pub name: String,
    /// Whether its screens run from right to left.
    pub right_to_left: bool,
}

impl From<cutlass_ffi::PhoneLanguage> for AppLanguage {
    fn from(language: cutlass_ffi::PhoneLanguage) -> Self {
        Self {
            tag: language.tag.to_owned(),
            name: language.name.to_owned(),
            right_to_left: language.right_to_left,
        }
    }
}

/// What fills a variable of a message. A count is a number, not its digits:
/// the number picks the plural.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum TextValue {
    Words { words: String },
    Whole { number: i64 },
    Decimal { number: f64 },
}

/// A variable of a message, by the name it has there without the `$`.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct TextArg {
    pub name: String,
    pub value: TextValue,
}

impl From<TextArg> for cutlass_ffi::TextArg {
    fn from(arg: TextArg) -> Self {
        Self {
            name: arg.name,
            value: match arg.value {
                TextValue::Words { words } => cutlass_ffi::TextValue::Words(words),
                TextValue::Whole { number } => cutlass_ffi::TextValue::Whole(number),
                TextValue::Decimal { number } => cutlass_ffi::TextValue::Decimal(number),
            },
        }
    }
}

/// Every language for the setting's list, English first and the rest by tag.
#[uniffi::export]
#[must_use]
pub fn languages() -> Vec<AppLanguage> {
    cutlass_ffi::languages()
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Show the app in the language of `setting`, a tag or empty to follow the
/// phone, and give the language that is. `system_tags` are the phone's
/// languages, the preferred one first. A setting this version does not know
/// follows the phone too. Call it at start and when the setting changes, then
/// draw the screens again.
#[uniffi::export]
pub fn set_language(setting: String, system_tags: Vec<String>) -> AppLanguage {
    cutlass_ffi::set_language(&setting, &system_tags).into()
}

/// The words of the message `id`, with its variables filled in, or those of
/// its attribute for `id.attribute`. A translation that is missing shows in
/// English.
#[uniffi::export]
#[must_use]
pub fn text(id: String, args: Vec<TextArg>) -> String {
    let args: Vec<cutlass_ffi::TextArg> = args.into_iter().map(Into::into).collect();
    cutlass_ffi::text(&id, &args)
}

/// The words of messages without variables, in the order asked for: a
/// screen's words in one call.
#[uniffi::export]
#[must_use]
pub fn texts(ids: Vec<String>) -> Vec<String> {
    cutlass_ffi::texts(&ids)
}

#[cfg(test)]
mod tests {
    use super::{AppLanguage, TextArg, TextValue, languages, set_language, text, texts};

    // One test, since the language is the whole process's.
    #[test]
    fn a_phone_lists_the_languages_picks_one_and_gets_its_words() {
        let arabic = AppLanguage {
            tag: "ar".to_owned(),
            name: "العربية".to_owned(),
            right_to_left: true,
        };
        assert_eq!(languages().len(), cutlass_ffi::languages().len());
        assert!(languages().contains(&arabic));
        assert_eq!(
            set_language(String::new(), vec!["ar-EG".to_owned()]),
            arabic
        );
        let ids = vec!["action-undo".to_owned(), "action-redo".to_owned()];
        let words = texts(ids);
        assert_eq!(words[0], text("action-undo".to_owned(), Vec::new()));

        set_language("en".to_owned(), Vec::new());
        assert_ne!(words[0], text("action-undo".to_owned(), Vec::new()));
        let clips = |value: TextValue| {
            let count = TextArg {
                name: "count".to_owned(),
                value,
            };
            text("sample-clips".to_owned(), vec![count])
        };
        assert_eq!(clips(TextValue::Whole { number: 1 }), "1 clip");
        assert_eq!(clips(TextValue::Decimal { number: 2.5 }), "2.5 clips");
        let words = "many".to_owned();
        assert_eq!(clips(TextValue::Words { words }), "many clips");
    }
}
