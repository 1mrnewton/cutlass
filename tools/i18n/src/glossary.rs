//! `glossary.txt`: one `term = words` to a line. English says what each
//! editing term means; a language says which word it uses.
//!
//! A sheet asks for a word that is missing as a message, `glossary-blend-mode`
//! for "blend mode", since a sheet holds nothing else.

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
            let what = if slug(term).is_empty() || said.is_empty() {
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
            .find(|(known, _)| slug(known) == slug(term))
            .map(|(_, words)| words.as_str())
    }

    /// The term a sheet's entry asks for.
    pub(crate) fn asked(&self, id: &str) -> Option<&str> {
        let wanted = id.strip_prefix(ASKED)?;
        let mut terms = self.terms.iter().map(|(term, _)| term.as_str());
        terms.find(|term| slug(term) == wanted)
    }

    /// The terms that `language` has no word for, with what they mean.
    pub(crate) fn lacked<'g>(
        &'g self,
        language: &'g Self,
    ) -> impl Iterator<Item = (&'g str, &'g str)> {
        self.terms
            .iter()
            .filter(|(term, _)| language.word(term).is_none())
            .map(|(term, meaning)| (term.as_str(), meaning.as_str()))
    }

    /// `text`, a language's file, with `words` for some of the terms. `self`
    /// is the English, whose order they go in. All else stays as it is.
    pub(crate) fn filed(&self, text: &str, words: &[(&str, String)]) -> String {
        let text = match text.trim_start_matches('\u{feff}') {
            "" => HEAD,
            text => text,
        };
        let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
        // The line of the last term met, to put the next one under.
        let mut last = None;
        for (term, _) in &self.terms {
            let new = words.iter().find(|(known, _)| known == term);
            let line = new.map(|(term, words)| format!("{term} = {words}"));
            let at = lines.iter().position(|line| {
                let line = line.trim();
                !line.starts_with('#')
                    && line
                        .split_once('=')
                        .is_some_and(|(known, _)| slug(known.trim()) == slug(term))
            });
            match (at, line) {
                (Some(at), line) => {
                    if let Some(line) = line {
                        lines[at] = line;
                    }
                    last = Some(at);
                }
                (None, Some(line)) => {
                    let at = last.map_or(lines.len(), |last| last + 1);
                    lines.insert(at, line);
                    last = Some(at);
                }
                (None, None) => {}
            }
        }
        lines.join("\n") + "\n"
    }

    /// The terms of `language` that `self`, the English, does not have.
    pub(crate) fn unknown<'g>(&'g self, language: &'g Self) -> impl Iterator<Item = &'g str> {
        let terms = language.terms.iter().map(|(term, _)| term.as_str());
        terms.filter(|term| self.word(term).is_none())
    }

    /// `text`, a language's file, without the lines of `terms`. All else
    /// stays as it is.
    pub(crate) fn without(text: &str, terms: &[&str]) -> String {
        let gone = |line: &str| {
            let line = line.trim_start_matches('\u{feff}').trim();
            !line.starts_with('#')
                && line.split_once('=').is_some_and(|(known, _)| {
                    terms.iter().any(|term| slug(term) == slug(known.trim()))
                })
        };
        text.split_inclusive('\n')
            .filter(|line| !gone(line))
            .collect()
    }
}

/// Starts the id a sheet asks for a term by.
pub(crate) const ASKED: &str = "glossary-";

const HEAD: &str = "\
# The word this language uses for each editing term. What a term means is in
# locales/en/glossary.txt.

";

/// The id a sheet asks for `term` by.
pub(crate) fn id(term: &str) -> String {
    format!("{ASKED}{}", slug(term))
}

/// `term` as a part of an id. Two terms that give the same are one term.
fn slug(term: &str) -> String {
    let words = term.split(|sign: char| !sign.is_alphanumeric());
    let words: Vec<String> = words
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect();
    words.join("-")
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
