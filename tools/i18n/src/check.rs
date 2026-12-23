//! What is wrong in the language folders, and what is not translated yet.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

use crate::apart::{self, alike, unlike};
use crate::apply::direction;
use crate::glossary::ASKED;
use crate::judge::{judge, sound};
use crate::pattern::{Reading, parts};
use crate::plurals::forms;
use crate::tree::{Area, DIRECTION, Entry, FACTS, Fault, Locale, NAME, Pair, Tree};

/// A fault, with its file.
#[derive(Debug)]
pub(crate) struct Problem {
    pub(crate) path: PathBuf,
    pub(crate) fault: Fault,
}

impl fmt::Display for Problem {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Fault { line, id, what } = &self.fault;
        write!(out, "{}:{line}: {id} {what}", self.path.display())
    }
}

#[derive(Debug, Default)]
pub(crate) struct Report {
    /// What must be put right.
    pub(crate) errors: Vec<Problem>,
    /// What is only not done yet. The app shows English, or older words.
    pub(crate) warnings: Vec<String>,
}

impl Report {
    fn error(&mut self, area: &Area, fault: Fault) {
        self.errors.push(Problem {
            path: area.path.clone(),
            fault,
        });
    }
}

pub(crate) fn check(tree: &Tree) -> Report {
    let mut report = Report::default();
    english(tree, &mut report);
    for locale in &tree.others {
        language(tree, locale, &mut report);
    }
    report
}

fn files(locale: &Locale, report: &mut Report) {
    for (path, fault) in locale.damage() {
        report.errors.push(Problem {
            path: path.to_owned(),
            fault,
        });
    }
    for fault in &locale.glossary.faults {
        report.errors.push(Problem {
            path: locale.path.join("glossary.txt"),
            fault: fault.clone(),
        });
    }
}

fn english(tree: &Tree, report: &mut Report) {
    files(&tree.english, report);
    let forms = tree.english.id.as_ref().map(forms).unwrap_or_default();
    for (area, entry) in tree.english.entries() {
        if entry.note.iter().all(|line| line.trim().is_empty()) {
            let what = "has no context note: say above it where it shows, \
                        and what each variable is";
            report.error(area, entry.fault(what));
        }
        if entry.id().starts_with(ASKED) {
            let what =
                "starts as a sheet's entry for a glossary term does: name the area otherwise";
            report.error(area, entry.fault(what));
        }
        if !plain_name(entry.id()) {
            let what = "must be in lower case letters, digits and single hyphens";
            report.error(area, entry.fault(what));
        }
        for other in unlike(entry) {
            if !tree.wanted().any(|one| one.id() == other) {
                let what = format!("is said to be unlike {other}, which is not a message");
                report.error(area, entry.fault(what));
            }
        }
        wrong(area, entry, sound(&entry.message, &forms), report);
    }
    facts(&tree.english, report);
}

fn language(tree: &Tree, locale: &Locale, report: &mut Report) {
    files(locale, report);
    let tag = &locale.tag;
    let whole = |what: String| Problem {
        path: locale.path.clone(),
        fault: Fault {
            line: 1,
            id: tag.clone(),
            what,
        },
    };
    let Some(id) = &locale.id else {
        report
            .errors
            .push(whole("is not a language tag".to_owned()));
        return;
    };
    if id.to_string() != *tag {
        report.errors.push(whole(format!("must be written {id}")));
    }
    if locale.areas.is_empty() {
        report.warnings.push(format!(
            "{tag} has no words yet, so the app does not list it"
        ));
        return;
    }
    facts(locale, report);
    let forms = forms(id);
    let standing = tree.standing(locale);
    // One made from other English may well differ from today's. The app shows
    // it, or English where it no longer fits, so it only wants redoing.
    let unmarked = standing
        .stale
        .iter()
        .filter(|pair| pair.entry.made_from().is_none());
    for pair in standing.current.iter().chain(unmarked) {
        let faults = judge(&pair.english.message, &pair.entry.message, &forms);
        wrong(pair.area, pair.entry, faults, report);
    }
    let current: HashMap<&str, &Pair<'_>> = standing
        .current
        .iter()
        .map(|pair| (pair.entry.id(), pair))
        .collect();
    for (one, other) in alike(tree, |id| current.get(id).map(|pair| pair.entry)) {
        if let Some(pair) = current.get(one.id()) {
            report.error(pair.area, one.fault(apart::fault(other.id())));
        }
    }
    let total = standing.total;
    let mut warn = |ids: Vec<&str>, what: &str| {
        if !ids.is_empty() {
            let count = ids.len();
            let warning = format!("{tag}: {count} of {total} {what}: {}", ids.join(", "));
            report.warnings.push(warning);
        }
    };
    warn(
        standing.missing.iter().map(|one| one.id()).collect(),
        "not translated",
    );
    warn(
        standing.stale.iter().map(|pair| pair.entry.id()).collect(),
        "translated from other English than today's",
    );
    if !standing.unused.is_empty() {
        let ids: Vec<&str> = standing.unused.iter().map(|one| one.id()).collect();
        report.warnings.push(format!(
            "{tag}: {} unused, as English no longer has them (tidy takes them out): {}",
            ids.len(),
            ids.join(", ")
        ));
    }
    let ours = &tree.english.glossary;
    let unknown = locale.glossary.terms.iter().map(|(term, _)| term.as_str());
    let unknown: Vec<&str> = unknown.filter(|term| ours.word(term).is_none()).collect();
    if !unknown.is_empty() {
        report.warnings.push(format!(
            "{tag}: glossary terms that English does not have: {}",
            unknown.join(", ")
        ));
    }
    let lacked: Vec<&str> = ours
        .lacked(&locale.glossary)
        .map(|(term, _)| term)
        .collect();
    if !lacked.is_empty() {
        report.warnings.push(format!(
            "{tag}: glossary terms with no word yet (todo asks for them): {}",
            lacked.join(", ")
        ));
    }
}

fn wrong(area: &Area, entry: &Entry, faults: Vec<(Option<String>, String)>, report: &mut Report) {
    for (attribute, what) in faults {
        let line = entry.line_of(attribute.as_deref());
        let fault = Fault {
            line,
            ..entry.fault(what)
        };
        report.error(area, fault);
    }
}

/// A language must name itself and its direction, or it cannot be picked.
fn facts(locale: &Locale, report: &mut Report) {
    let area = locale.area(FACTS);
    for id in [NAME, DIRECTION] {
        let entry = area.and_then(|area| area.entry(id));
        if let (Some(area), Some(entry)) = (area, entry) {
            let bare = parts(&entry.message).count() == 1
                && parts(&entry.message).all(|(name, pattern)| {
                    name.is_none() && Reading::of(pattern).variables().is_empty()
                });
            if !bare || entry.words().is_none_or(|words| words.is_empty()) {
                report.error(area, entry.fault("must be plain words"));
            } else if id == DIRECTION
                && let Some(fault) = direction(entry)
            {
                report.error(area, fault);
            }
        } else {
            report.errors.push(Problem {
                path: locale.path.join(format!("{FACTS}.ftl")),
                fault: Fault {
                    line: 1,
                    id: id.to_owned(),
                    what: "is missing: every language says it about itself".to_owned(),
                },
            });
        }
    }
}

/// Whether code can name it the way it names the others.
fn plain_name(id: &str) -> bool {
    id.split('-').all(|word| {
        !word.is_empty()
            && word
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
    })
}
