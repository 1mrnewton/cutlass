//! `en-XA`: English with accents, about a third longer and in brackets.
//! Plain words on the screen were never moved to a message, and a missing
//! bracket is a clipped one.

use std::borrow::Cow;

pub(crate) const TAG: &str = "en-XA";
pub(crate) const NAME: &str = "English (stretched)";

/// Accents a message's text. Variables are not passed here. Vowels are a
/// little over a third of English, so doubling them gives the length.
#[must_use]
pub fn accent(text: &str) -> Cow<'_, str> {
    let mut out = String::with_capacity(text.len() * 2);
    for letter in text.chars() {
        let (accented, times) = match letter {
            'a' => ('á', 2),
            'e' => ('é', 2),
            'i' => ('í', 2),
            'o' => ('ó', 2),
            'u' => ('ú', 2),
            'A' => ('Á', 2),
            'E' => ('É', 2),
            'I' => ('Í', 2),
            'O' => ('Ó', 2),
            'U' => ('Ú', 2),
            'c' => ('ç', 1),
            'n' => ('ñ', 1),
            'y' => ('ý', 1),
            'C' => ('Ç', 1),
            'N' => ('Ñ', 1),
            'Y' => ('Ý', 1),
            other => (other, 1),
        };
        for _ in 0..times {
            out.push(accented);
        }
    }
    Cow::Owned(out)
}

/// Encloses a whole message, so that a clipped one shows.
#[must_use]
pub fn bracket(words: &str) -> String {
    format!("[{words}]")
}
