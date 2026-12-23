//! The app's words for a phone, in the language of its settings or of the
//! system. The words are `cutlass-i18n`'s, the ones the desktop shows.
//!
//! A shell calls [`set_language`] once at start and again when its setting
//! changes, then asks for words. [`texts`] gives a screen all of its words in
//! one call.
//!
//! The translation tool reads Rust. An id that only Swift or Kotlin asks for
//! is declared here with `cutlass_i18n::keys!`, or `cargo test -p i18n` calls
//! its message unused.

use cutlass_i18n::Language;
use cutlass_i18n::support::{Value, format};

/// A language the app has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhoneLanguage {
    /// What a setting keeps, such as `pt-BR`.
    pub tag: &'static str,
    /// Its name in the language itself, never translated.
    pub name: &'static str,
    /// Whether its screens run from right to left.
    pub right_to_left: bool,
}

impl From<Language> for PhoneLanguage {
    fn from(language: Language) -> Self {
        Self {
            tag: language.tag(),
            name: language.name(),
            right_to_left: language.rtl(),
        }
    }
}

/// What fills a variable of a message. A count is a number, not its digits:
/// the number picks the plural.
#[derive(Clone, Debug, PartialEq)]
pub enum TextValue {
    Words(String),
    Whole(i64),
    /// Shown as it is, with the decimal sign of the language: round it first.
    Decimal(f64),
}

/// A variable of a message, by the name it has there without the `$`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextArg {
    pub name: String,
    pub value: TextValue,
}

/// Every language for the setting's list, English first and the rest by tag.
#[must_use]
pub fn languages() -> Vec<PhoneLanguage> {
    cutlass_i18n::languages()
        .iter()
        .map(|language| (*language).into())
        .collect()
}

/// Show the app in the language of `setting`, a tag or empty to follow the
/// system, and give the language that is. `system_tags` are the phone's
/// languages, the preferred one first.
///
/// A setting this version does not know follows the system too, so a shell
/// keeps it as it is. The language is the whole process's.
pub fn set_language(setting: &str, system_tags: &[String]) -> PhoneLanguage {
    let language = cutlass_i18n::choose(setting, system_tags);
    if language != cutlass_i18n::current() {
        cutlass_logger::info!("the app is shown in {}", language.tag());
    }
    cutlass_i18n::set_current(language);
    language.into()
}

/// The words of the message `id`, with its variables filled in, or those of
/// its attribute for `id.attribute`. English stands in for a translation that
/// is missing, and an id English lacks shows its own words and is logged.
#[must_use]
pub fn text(id: &str, args: &[TextArg]) -> String {
    let variables: Vec<(&str, Value<'_>)> = args
        .iter()
        .map(|arg| {
            let value = match &arg.value {
                TextValue::Words(words) => Value::from(words.as_str()),
                TextValue::Whole(number) => Value::from(*number),
                TextValue::Decimal(number) => Value::from(*number),
            };
            (arg.name.as_str(), value)
        })
        .collect();
    format(id, &variables)
}

/// The words of messages without variables, in the order asked for.
#[must_use]
pub fn texts(ids: &[String]) -> Vec<String> {
    ids.iter()
        .map(|id| cutlass_i18n::text(id).to_owned())
        .collect()
}
