//! The app's words, in every language.
//!
//! English is the source and the fallback. The words live in
//! `locales/<tag>/<area>.ftl` ([Fluent](https://projectfluent.org)) and are
//! embedded by the build script; the README says how to add a message or a
//! language.
//!
//! The window asks for its words on every frame, so a message with no
//! variables is resolved once per language and handed out as `&'static str`:
//! [`t!`] then costs an index into a table. A message with variables is
//! formatted at each call.
//!
//! A message a language lacks shows in English. An id English lacks is a bug:
//! it is logged once and shows as its own words, never as a blank or a key.
//!
//! The language is English until a shell calls [`set_current`], so
//! `cutlass mcp`, the command line and the logs stay English.

#![forbid(unsafe_code)]

mod catalog;
mod fold;
mod plural;
mod pseudo;
#[cfg(test)]
#[path = "../build/scan.rs"]
mod scan;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU16, Ordering};

use catalog::{Catalog, Folder};

include!(concat!(env!("OUT_DIR"), "/locales.rs"));

/// The environment variable that picks the language of a debug build, over
/// the setting. It is the way to `en-XA`, the stretched, accented English that
/// shows untranslated text and clipped layouts.
pub const LANGUAGE_ENV: &str = "CUTLASS_LANGUAGE";

static CATALOG: LazyLock<Catalog> =
    LazyLock::new(|| Catalog::new(EMBEDDED.iter().map(Folder::embedded).collect()));

static CURRENT: AtomicU16 = AtomicU16::new(Language::ENGLISH.0);

thread_local! {
    /// The language [`within`] chose for this thread.
    static WITHIN: Cell<Option<Language>> = const { Cell::new(None) };
}

/// One of the languages the app has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Language(u16);

impl Language {
    /// The source language, and the fallback.
    pub(crate) const ENGLISH: Self = Self(0);

    /// The tag its folder is named by, such as `pt-BR`.
    #[must_use]
    pub fn tag(self) -> &'static str {
        &CATALOG.about(self).tag
    }

    /// Its name in the language itself, such as `Deutsch`.
    #[must_use]
    pub fn name(self) -> &'static str {
        &CATALOG.about(self).name
    }

    /// Whether it is written from right to left.
    #[must_use]
    pub fn rtl(self) -> bool {
        CATALOG.about(self).rtl
    }

    /// The language with this tag, whatever its case. A debug build also
    /// knows `en-XA`, which [`languages`] does not list.
    #[must_use]
    pub fn from_tag(tag: &str) -> Option<Self> {
        CATALOG.tagged(tag)
    }
}

/// Every language, English first and the rest by tag.
#[must_use]
pub fn languages() -> &'static [Language] {
    CATALOG.languages()
}

/// The language to show for the user's `setting`, a tag or empty to follow
/// the system, and the `system`'s languages, the preferred one first.
///
/// A setting that names no language follows the system. Each system language
/// is tried exactly, then by its script and region, then on its own; when
/// none is known the answer is English. In a debug build
/// [`LANGUAGE_ENV`] comes before all of these.
#[must_use]
pub fn choose(setting: &str, system: &[String]) -> Language {
    let forced = if cfg!(debug_assertions) {
        std::env::var(LANGUAGE_ENV).ok()
    } else {
        None
    };
    CATALOG.choose(forced.as_deref(), setting, system)
}

/// Shows the app in `language` from the next lookup on, in every thread.
pub fn set_current(language: Language) {
    CURRENT.store(language.0, Ordering::Relaxed);
}

/// The language lookups answer in, on this thread.
#[must_use]
pub fn current() -> Language {
    WITHIN
        .get()
        .unwrap_or_else(|| Language(CURRENT.load(Ordering::Relaxed)))
}

/// Runs `work` in `language` on this thread, and leaves every other thread as
/// it is.
pub fn within<R>(language: Language, work: impl FnOnce() -> R) -> R {
    /// Puts the language back even when `work` panics.
    struct Back(Option<Language>);
    impl Drop for Back {
        fn drop(&mut self) {
            WITHIN.set(self.0);
        }
    }
    let _back = Back(WITHIN.replace(Some(language)));
    work()
}

/// The words of a message whose id is made at run time and takes no
/// variables. `id.attribute` names a message's attribute. Declare the ids
/// with [`keys!`] where they are made.
#[must_use]
pub fn text(id: &str) -> &'static str {
    CATALOG.text(current(), CATALOG.slot(id), id)
}

/// A message in English and in the current language, for a search that finds
/// either.
#[must_use]
pub fn both(id: &str) -> (&'static str, &'static str) {
    CATALOG.both(current(), id)
}

/// Whether every word of `query` is somewhere in the message, in English or
/// in the current language. Case, accents, Arabic vowel marks, the dot under
/// a Hindi letter and the width or kind of a kana letter make no difference.
/// An empty query matches.
///
/// This is for a person's search. `catalog.search`, the assistant's, is
/// English in every language and does not come here.
#[must_use]
pub fn matches(id: &str, query: &str) -> bool {
    CATALOG.matches(current(), id, query)
}

/// `number` for a message, rounded to `places` decimals, all of them shown:
/// `t!("...", size = decimal(2.5, 1))` reads 2.5 in English and 2,5 in German.
/// Text made with `format!` would keep the English point.
#[must_use]
pub fn decimal(number: f64, places: usize) -> support::Value<'static> {
    plural::decimal(number, places)
}

/// The words of a message, in the current language.
///
/// ```
/// use cutlass_i18n::t;
///
/// let words: &'static str = t!("sample-plain");
/// assert_eq!(words, "Nothing to see here");
/// let words: String = t!("sample-clips", count = 2);
/// assert_eq!(words, "2 clips");
/// ```
///
/// The id is a literal, so the tools can find it. A call remembers where its
/// message is, and one without variables does not allocate.
#[macro_export]
macro_rules! t {
    ($id:literal $(,)?) => {{
        static SLOT: $crate::support::Slot = $crate::support::Slot::empty();
        SLOT.text($id)
    }};
    ($id:literal, $($name:ident = $value:expr),+ $(,)?) => {{
        static SLOT: $crate::support::Slot = $crate::support::Slot::empty();
        SLOT.format(
            $id,
            &[$((stringify!($name), $crate::support::Value::from($value))),+],
        )
    }};
}

/// Declares the ids that are made at run time beside it: each literal is an
/// id, or the start of ids when it ends in `-`. It expands to nothing; the
/// translation tool reads it, so those messages count as used.
///
/// ```
/// cutlass_i18n::keys!("sample-");
/// ```
#[macro_export]
macro_rules! keys {
    ($($prefix:literal),+ $(,)?) => {};
}

/// What [`t!`] expands to, and the call for ids and variables that both come
/// from outside Rust. Use the macro where the id is known.
#[doc(hidden)]
pub mod support {
    use std::sync::atomic::{AtomicU32, Ordering};

    pub use fluent_bundle::FluentValue as Value;

    /// For `tools/i18n`, which writes the pseudo-language to files.
    pub use crate::pseudo::{accent, bracket};

    use super::{CATALOG, current};

    /// A message's place, remembered at its call site: 0 before the first
    /// call, otherwise one more than what the catalog said.
    pub struct Slot(AtomicU32);

    impl Slot {
        #[must_use]
        pub const fn empty() -> Self {
            Self(AtomicU32::new(0))
        }

        fn of(&self, id: &str) -> Option<u32> {
            const UNKNOWN: u32 = u32::MAX;
            match self.0.load(Ordering::Relaxed) {
                0 => {
                    let slot = CATALOG.slot(id);
                    let kept = slot.map_or(UNKNOWN, |slot| slot + 1);
                    self.0.store(kept, Ordering::Relaxed);
                    slot
                }
                UNKNOWN => None,
                kept => Some(kept - 1),
            }
        }

        #[must_use]
        pub fn text(&self, id: &str) -> &'static str {
            CATALOG.text(current(), self.of(id), id)
        }

        #[must_use]
        pub fn format(&self, id: &str, variables: &[(&str, Value<'_>)]) -> String {
            CATALOG.format(current(), self.of(id), id, variables)
        }
    }

    /// The words of a message whose id and variables come from the phones.
    #[must_use]
    pub fn format(id: &str, variables: &[(&str, Value<'_>)]) -> String {
        CATALOG.format(current(), CATALOG.slot(id), id, variables)
    }
}
