//! Whether a translation can stand where its English does.

use std::collections::BTreeSet;

use crate::kept::{formats, hidden, marks};
use crate::pattern::{BLANK, Key, Message, Path, Pattern, Reading, Select, parts};
use crate::plurals::{Form, listed};

/// What is wrong, and in which attribute, or in the value.
pub(crate) type Wrong = (Option<String>, String);

/// What is wrong with an English message by itself.
pub(crate) fn sound(english: &Message, forms: &[Form]) -> Vec<Wrong> {
    let mut wrong = Vec::new();
    for (name, pattern) in parts(english) {
        let reading = Reading::of(pattern);
        let mut faults = reading.wrong.clone();
        for select in &reading.selects {
            faults.extend(repeated(select));
            if select.is_plural() {
                faults.extend(lacking(select, forms));
                faults.extend(needless(select, forms));
            }
        }
        for path in &reading.paths {
            faults.extend(unshowable(path));
        }
        report(&mut wrong, name, faults);
    }
    wrong
}

/// What keeps `translation` from standing for `english`. `forms` are the
/// plural forms its language needs.
pub(crate) fn judge(english: &Message, translation: &Message, forms: &[Form]) -> Vec<Wrong> {
    let mut wrong = Vec::new();
    let mut seen = BTreeSet::new();
    for (name, theirs) in parts(translation) {
        let faults = if !seen.insert(name) {
            vec!["is written twice".to_owned()]
        } else if let Some((_, ours)) = parts(english).find(|(ours, _)| *ours == name) {
            compare(ours, theirs, forms)
        } else {
            vec!["is not in the English".to_owned()]
        };
        report(&mut wrong, name, faults);
    }
    for (name, _) in parts(english) {
        if !seen.contains(&name) {
            report(&mut wrong, name, vec!["is missing".to_owned()]);
        }
    }
    wrong
}

/// Adds each fault once: many combinations share one.
fn report(wrong: &mut Vec<Wrong>, part: Option<&str>, faults: Vec<String>) {
    for fault in faults {
        let one = match part {
            Some(name) => (Some(name.to_owned()), format!("its .{name} {fault}")),
            None => (None, fault),
        };
        if !wrong.contains(&one) {
            wrong.push(one);
        }
    }
}

fn compare(english: &Pattern, translation: &Pattern, forms: &[Form]) -> Vec<String> {
    let (ours, theirs) = (Reading::of(english), Reading::of(translation));
    let mut faults = theirs.wrong.clone();
    let known = ours.variables();
    for name in theirs.variables().difference(&known) {
        faults.push(if known.is_empty() {
            format!("uses ${name}, and the English has no variables")
        } else {
            let all: Vec<String> = known.iter().map(|name| format!("${name}")).collect();
            format!(
                "uses ${name}, which is not in the English: it has {}",
                all.join(", ")
            )
        });
    }
    let find = |select: &Select, all: &[Select]| -> Option<usize> {
        all.iter().position(|one| one.variable == select.variable)
    };
    for select in &theirs.selects {
        faults.extend(repeated(select));
        match find(select, &ours.selects).map(|at| &ours.selects[at]) {
            Some(ours) if !ours.is_plural() => faults.extend(other_cases(ours, select)),
            _ if select.is_plural() => {
                faults.extend(lacking(select, forms));
                faults.extend(needless(select, forms));
            }
            _ => faults.push(format!(
                "chooses on ${} by something other than plural forms with *[other]",
                select.variable
            )),
        }
    }
    for select in &ours.selects {
        if find(select, &theirs.selects).is_some() {
            continue;
        }
        if !select.is_plural() {
            let keys: Vec<String> = select.keys.iter().map(Key::to_string).collect();
            faults.push(format!(
                "does not choose on ${}, as the English does with {}",
                select.variable,
                keys.join(" ")
            ));
        } else if forms.len() > 1 {
            faults.push(format!(
                "lacks the plural forms of ${}: {}",
                select.variable,
                listed(forms)
            ));
        }
    }
    if !faults.is_empty() {
        // The texts cannot be paired until the choices match.
        return faults;
    }
    for path in &theirs.paths {
        faults.extend(unshowable(path));
        if let Some(english) = counterpart(&ours, path) {
            faults.extend(differences(english, path, &theirs, forms));
        }
    }
    faults
}

/// A case written twice, of which only the first would show.
fn repeated(select: &Select) -> Option<String> {
    let twice = (1..select.keys.len()).find(|&at| select.keys[..at].contains(&select.keys[at]))?;
    Some(format!(
        "has {} of ${} twice",
        select.keys[twice], select.variable
    ))
}

/// The plural forms that a choice leaves out.
fn lacking(select: &Select, forms: &[Form]) -> Option<String> {
    let lacked: Vec<&Form> = forms
        .iter()
        .filter(|form| !select.keys.iter().any(|key| key.is(form.name)))
        .collect();
    (!lacked.is_empty()).then(|| {
        let many = if lacked.len() == 1 { "form" } else { "forms" };
        format!(
            "lacks the plural {many} of ${}: {}",
            select.variable,
            listed(lacked)
        )
    })
}

/// The plural forms of a choice that no number takes in the language, so that
/// nobody would ever see their words.
fn needless(select: &Select, forms: &[Form]) -> Option<String> {
    let mut keys = select.keys.iter();
    let key = keys.find(|key| match key {
        Key::Word(name) => !forms.iter().any(|form| form.name == name),
        Key::Number(_) => false,
    })?;
    Some(format!(
        "has a plural form {key} of ${} that this language does not have: it has {}",
        select.variable,
        listed(forms)
    ))
}

/// How the cases of a choice that does not count differ from the English.
fn other_cases(ours: &Select, theirs: &Select) -> Vec<String> {
    let variable = &theirs.variable;
    let mut faults = Vec::new();
    for key in &ours.keys {
        if !theirs.keys.contains(key) {
            faults.push(format!("lacks the case {key} of ${variable}"));
        }
    }
    for key in &theirs.keys {
        if !ours.keys.contains(key) {
            faults.push(format!(
                "has a case {key} of ${variable} that is not in the English"
            ));
        }
    }
    if faults.is_empty()
        && ours.default != theirs.default
        && let Some(default) = &ours.default
    {
        faults.push(format!("must have * before {default}, as the English does"));
    }
    faults
}

/// What no text may be, in any language.
fn unshowable(path: &Path) -> Option<String> {
    let place = path.place();
    if path.text.contains(BLANK) {
        return Some(format!("still has {BLANK} to fill in{place}"));
    }
    if let Some(hidden) = hidden(&path.text) {
        let code = u32::from(hidden);
        return Some(format!(
            "has the control character U+{code:04X}{place}, which does not show"
        ));
    }
    path.text
        .trim()
        .is_empty()
        .then(|| format!("is empty{place}"))
}

/// The English for the same choices as `path`. A plural form stands for
/// `other`, as languages have different ones.
fn counterpart<'r>(ours: &'r Reading, path: &Path) -> Option<&'r Path> {
    let plural = |variable: &str| {
        ours.selects
            .iter()
            .any(|select| select.variable == variable && select.is_plural())
    };
    let has = |variable: &str, wanted: &Key| {
        let mut selects = ours.selects.iter();
        selects.any(|select| select.variable == variable && select.keys.contains(wanted))
    };
    let matches = |english: &&Path| {
        english.choices.iter().all(|(variable, key)| {
            let chosen = path.chosen(variable);
            if !plural(variable) {
                return chosen.is_none_or(|chosen| chosen == key);
            }
            match chosen {
                // "0" may say something else than the rest, as "No clips" does.
                Some(number @ Key::Number(_)) if has(variable, number) => number == key,
                _ => key.is("other"),
            }
        })
    };
    ours.paths.iter().find(matches).or(ours.paths.last())
}

/// What the English says that the translation dropped or changed.
fn differences(english: &Path, path: &Path, theirs: &Reading, forms: &[Form]) -> Vec<String> {
    let place = path.place();
    let mut faults = Vec::new();
    for name in english.shown.difference(&path.shown) {
        // "One clip" needs no digit where only 1 can come here.
        let said = path.chosen(name).is_some_and(|key| match key {
            Key::Number(_) => true,
            Key::Word(word) => {
                let counts = theirs
                    .selects
                    .iter()
                    .any(|select| select.variable == *name && select.is_plural());
                counts && forms.iter().any(|form| form.name == word && form.single)
            }
        });
        if !said {
            faults.push(format!("lost the variable ${name}{place}"));
        }
    }
    let (ours, kept) = (marks(&english.text), marks(&path.text));
    for (mark, count) in &ours {
        let now = kept.get(mark).copied().unwrap_or(0);
        if now != *count {
            faults.push(format!(
                "must keep {mark} as it is{place}: the English has it {}, this {}",
                times(*count),
                times(now)
            ));
        }
    }
    for mark in kept.keys().filter(|mark| !ours.contains_key(*mark)) {
        faults.push(format!("has {mark}{place}, which is not in the English"));
    }
    for format in formats(&english.text).difference(&formats(&path.text)) {
        faults.push(format!(
            "must keep the file format {format} as it is{place}"
        ));
    }
    if english.text.contains('…') && !path.text.contains('…') {
        faults.push(if path.text.contains("...") {
            format!("has three full stops{place} where the English has one …")
        } else {
            format!("lost the …{place}")
        });
    }
    faults
}

fn times(count: usize) -> String {
    match count {
        0 => "not at all".to_owned(),
        1 => "once".to_owned(),
        2 => "twice".to_owned(),
        more => format!("{more} times"),
    }
}
