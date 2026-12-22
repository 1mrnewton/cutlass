//! `glossary.txt`: one `term = words` to a line. English says what each
//! editing term means; a language says which word it uses.

use std::path::Path;

use crate::pattern::BLANK;
use crate::tree::{Fault, optional};

#[derive(Debug, Default)]
pub(crate) struct Glossary {
    /// The terms and their words, in the order they are written. A term
    /// whose words are still to be filled in is left out.
    pub(crate) terms: Vec<(String, String)>,
    pub(crate) faults: Vec<Fault>,
}

impl Glossary {
    /// Reads the file. No file is an empty glossary.
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        Ok(Self::read(&optional(path)?.unwrap_or_default()))
    }

    pub(crate) fn read(text: &str) -> Self {
        let mut glossary = Self::default();
        for (line, words) in (1..).zip(text.trim_start_matches('\u{feff}').lines()) {
            let words = words.trim();
            if words.is_empty() || words.starts_with('#') {
                continue;
            }
            let (term, said) = words.split_once('=').unwrap_or((words, ""));
            let (term, said) = (term.trim(), said.trim());
            let what = if term.is_empty() || said.is_empty() {
                "is not written as \"term = words\""
            } else if glossary.word(term).is_some() {
                "is in the glossary twice"
            } else {
                if said != BLANK {
                    glossary.terms.push((term.to_owned(), said.to_owned()));
                }
                continue;
            };
            glossary.faults.push(Fault {
                line,
                id: term.to_owned(),
                what: what.to_owned(),
            });
        }
        glossary
    }

    pub(crate) fn word(&self, term: &str) -> Option<&str> {
        self.terms
            .iter()
            .find(|(known, _)| known.eq_ignore_ascii_case(term))
            .map(|(_, words)| words.as_str())
    }
}

/// Whether an English text uses a term, alone or in the plural.
pub(crate) fn uses(text: &str, term: &str) -> bool {
    let (text, term) = (text.to_lowercase(), term.to_lowercase());
    if term.is_empty() {
        return false;
    }
    text.match_indices(&term).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let rest = &text[at + term.len()..];
        let ends = |rest: &str| !rest.starts_with(char::is_alphanumeric);
        // `{$clip}` is a variable's name, not the word.
        let inside = before == Some('$');
        !inside
            && !before.is_some_and(char::is_alphanumeric)
            && ["", "s", "es"]
                .iter()
                .any(|plural| rest.strip_prefix(plural).is_some_and(ends))
    })
}

#[cfg(test)]
mod tests {
    use super::{Glossary, uses};

    #[test]
    fn a_term_is_found_as_a_word_and_in_the_plural() {
        assert!(uses("Split the Clip here", "clip"));
        assert!(uses("Two clips", "clip"));
        assert!(uses("Add a transition…", "Transition"));
        assert!(uses("Main track lock", "main track"));
        assert!(!uses("Clipped audio", "clip"));
        assert!(!uses("Eclipse", "clip"));
        assert!(!uses("Saved {$clip}", "clip"));
        assert!(!uses("Anything", ""));
    }

    #[test]
    fn a_line_that_is_not_a_term_is_a_fault() {
        let read = Glossary::read("# Terms\n\nclip = مقطع\nbin\n= x\nCLIP = y\ntrack = ____\n");
        assert_eq!(read.terms, [("clip".to_owned(), "مقطع".to_owned())]);
        let lines: Vec<usize> = read.faults.iter().map(|fault| fault.line).collect();
        assert_eq!(lines, [4, 5, 6]);
        assert_eq!(read.word("Clip"), Some("مقطع"));
        assert_eq!(read.word("track"), None);
    }
}
