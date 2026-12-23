//! Whether the code and the English messages agree: every message that is
//! asked for is there, with its variables, and every message is asked for.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use crate::check::Problem;
use crate::code::{Code, How};
use crate::pattern::{Reading, parts};
use crate::tree::{Entry, FACTS, Fault, SAMPLE, Tree};

pub(crate) fn check(tree: &Tree, code: &Code) -> Vec<Problem> {
    let known: HashMap<&str, &Entry> = tree
        .english
        .entries()
        .map(|(_, entry)| (entry.id(), entry))
        .collect();
    let mut problems = Vec::new();
    let mut used: BTreeSet<&str> = BTreeSet::new();
    let mut starts: BTreeSet<&str> = BTreeSet::new();
    for (source, one) in code.uses() {
        let mut wrong = |what: String| {
            problems.push(Problem {
                path: Path::new(&source.path).to_owned(),
                fault: Fault {
                    line: one.line,
                    id: one.id.clone(),
                    what,
                },
            });
        };
        if one.how == How::Declared && one.id.ends_with('-') {
            starts.insert(&one.id);
            if !known.keys().any(|id| id.starts_with(&one.id)) {
                wrong("is declared, but no English message starts with it".to_owned());
            }
            continue;
        }
        let (id, attribute) = match one.id.split_once('.') {
            Some((id, attribute)) => (id, Some(attribute)),
            None => (one.id.as_str(), None),
        };
        let Some(entry) = known.get(id) else {
            let area = id.split('-').next().unwrap_or(id);
            wrong(format!(
                "is not an English message: add it to crates/i18n/locales/en/{area}.ftl, \
                 with a note for translators above it"
            ));
            continue;
        };
        used.insert(id);
        let Some((_, words)) = parts(&entry.message).find(|(name, _)| *name == attribute) else {
            wrong(match attribute {
                Some(attribute) => format!("has no .{attribute} in English"),
                None => "has only attributes in English, so name one of them".to_owned(),
            });
            continue;
        };
        let reading = Reading::of(words);
        let wanted = reading.variables();
        match &one.how {
            How::Declared => {}
            How::Plain if wanted.is_empty() => {}
            How::Plain => wrong(format!(
                "needs {}: only t! can give a variable",
                listed(wanted)
            )),
            How::Macro(given) => {
                let given: BTreeSet<&str> = given.iter().map(String::as_str).collect();
                let lacks: BTreeSet<&str> = wanted.difference(&given).copied().collect();
                let extra: BTreeSet<&str> = given.difference(&wanted).copied().collect();
                if !lacks.is_empty() {
                    wrong(format!("is not given {}", listed(lacks)));
                }
                if !extra.is_empty() {
                    wrong(format!("is given {}, which it does not use", listed(extra)));
                }
            }
        }
    }
    for (area, entry) in tree.english.entries() {
        let id = entry.id();
        let spared = area.name == FACTS || area.name == SAMPLE;
        if spared || used.contains(id) || starts.iter().any(|start| id.starts_with(start)) {
            continue;
        }
        problems.push(Problem {
            path: area.path.clone(),
            fault: entry.fault(
                "is not used by any code: delete it, or declare it with keys! \
                 where its id is made",
            ),
        });
    }
    problems
}

fn listed(variables: BTreeSet<&str>) -> String {
    let all: Vec<String> = variables.iter().map(|name| format!("${name}")).collect();
    all.join(", ")
}
