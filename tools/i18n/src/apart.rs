//! Messages that must not read the same, because they do different things.
//!
//! Two English words can fall together in another language: Cut and Crop are
//! one word in Indonesian. The note of the English says so with `Unlike` and
//! the other message's id, and then every language has to tell them apart.

use crate::tree::{Entry, Tree};

/// The ids a note names after the word `Unlike`.
pub(crate) fn unlike(entry: &Entry) -> Vec<String> {
    let note = entry.note.join(" ");
    let words: Vec<&str> = note.split_whitespace().collect();
    words
        .windows(2)
        .filter(|pair| pair[0].eq_ignore_ascii_case("unlike"))
        .map(|pair| pair[1].trim_matches(|sign: char| !sign.is_ascii_alphanumeric()))
        // Other words after it are only prose.
        .filter(|id| id.contains('-'))
        .map(str::to_owned)
        .collect()
}

/// The pairs that `find` gives the same words for.
pub(crate) fn alike<'e>(
    tree: &Tree,
    find: impl Fn(&str) -> Option<&'e Entry>,
) -> Vec<(&'e Entry, &'e Entry)> {
    let said = |entry: &Entry| entry.words().map(|words| words.to_lowercase());
    let mut found = Vec::new();
    for english in tree.wanted() {
        let Some(one) = find(english.id()) else {
            continue;
        };
        let others = unlike(english);
        let others = others.iter().filter_map(|id| find(id));
        found.extend(
            others
                .filter(|other| said(one) == said(other))
                .map(|other| (one, other)),
        );
    }
    found
}

/// What is wrong with a message that reads as `other` does.
pub(crate) fn fault(other: &str) -> String {
    format!("reads the same as {other}, which does something else: the English note says what")
}
