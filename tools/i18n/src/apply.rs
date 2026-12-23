//! Takes a filled sheet back into the language's files.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::apart::{self, alike};
use crate::glossary::{ASKED, Glossary};
use crate::judge::judge;
use crate::pattern::{BLANK, Reading, canonical, fingerprint, is_blank, parts};
use crate::plurals::forms;
use crate::sheet::{LANGUAGE, written};
use crate::tree::{
    Area, DECIMAL, DIRECTION, Entry, FACTS, Fault, Locale, NAME, SAMPLE, Tree, mark, optional,
};

/// What a sheet did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Applied {
    pub(crate) tag: String,
    pub(crate) written: usize,
    /// Entries that say what the files already said.
    pub(crate) same: usize,
    pub(crate) blank: usize,
    /// Entries whose English changed after the sheet was made.
    pub(crate) outdated: Vec<String>,
    /// Messages dropped from the rewritten files, as English has none.
    pub(crate) dropped: Vec<String>,
}

/// Checks the whole sheet and files it, or changes nothing. The inner error
/// lists every line that must be put right.
pub(crate) fn apply(locales: &Path, sheet: &Path) -> Result<Result<Applied, Vec<Fault>>, String> {
    let tree = Tree::open(locales)?;
    let filled = Area::open(sheet)?;
    let locale = language(&tree, &filled)?;
    whole(&tree.english, "The English")?;
    whole(locale, "The language")?;
    let mut applied = Applied {
        tag: locale.tag.clone(),
        ..Applied::default()
    };
    let (new, terms, faults) = sort(&tree, locale, &filled, &mut applied)?;
    if !faults.is_empty() {
        return Ok(Err(faults));
    }
    let mut files = Vec::new();
    for area in &tree.english.areas {
        if new.keys().any(|id| area.entry(id).is_some()) {
            files.push(file(area, locale, &new, &mut applied)?);
        }
    }
    if !terms.is_empty() {
        let path = locale.path.join("glossary.txt");
        let old = optional(&path)?.unwrap_or_default();
        let text = tree.english.glossary.filed(&old, &terms);
        files.push((path, text));
    }
    write(&files)?;
    Ok(Ok(applied))
}

/// What [`tidy`] took out of one language.
pub(crate) struct Tidied {
    pub(crate) tag: String,
    /// The ids of messages.
    pub(crate) messages: Vec<String>,
    /// Terms of the glossary.
    pub(crate) terms: Vec<String>,
}

/// Takes the messages and the glossary's terms that English no longer has out
/// of every language, and a file that has no message left with them.
pub(crate) fn tidy(locales: &Path) -> Result<Vec<Tidied>, String> {
    let tree = Tree::open(locales)?;
    whole(&tree.english, "The English")?;
    let ours = &tree.english.glossary;
    if let Some(fault) = ours.faults.first() {
        // A term that cannot be read is not one that is gone.
        return Err(format!(
            "The English must be put right first. {}:{}: {} {}",
            tree.english.path.join("glossary.txt").display(),
            fault.line,
            fault.id,
            fault.what
        ));
    }
    let mut all = Vec::new();
    let mut files = Vec::new();
    let mut empty = Vec::new();
    for locale in &tree.others {
        whole(locale, &locale.tag)?;
        let mut applied = Applied::default();
        for area in &locale.areas {
            let english = tree.english.area(&area.name);
            let known =
                |entry: &Entry| english.is_some_and(|area| area.entry(entry.id()).is_some());
            match english {
                _ if area.entries.iter().all(known) => {}
                Some(english) if area.entries.iter().any(known) => {
                    files.push(file(english, locale, &New::new(), &mut applied)?);
                }
                _ => {
                    let ids = area.entries.iter().map(|entry| entry.id().to_owned());
                    applied.dropped.extend(ids);
                    empty.push(area.path.clone());
                }
            }
        }
        let terms: Vec<&str> = ours.unknown(&locale.glossary).collect();
        if !terms.is_empty() {
            let path = locale.path.join("glossary.txt");
            let text = Glossary::without(&optional(&path)?.unwrap_or_default(), &terms);
            files.push((path, text));
        }
        if !applied.dropped.is_empty() || !terms.is_empty() {
            all.push(Tidied {
                tag: locale.tag.clone(),
                messages: applied.dropped,
                terms: terms.into_iter().map(str::to_owned).collect(),
            });
        }
    }
    write(&files)?;
    for path in empty {
        fs::remove_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(all)
}

/// Refuses a language whose files are not all read as they are meant, since
/// writing them again would lose what was not read.
fn whole(language: &Locale, name: &str) -> Result<(), String> {
    match language.damage().into_iter().next() {
        None => Ok(()),
        Some((path, fault)) => Err(format!(
            "{name} must be put right first. {}:{}: {} {}",
            path.display(),
            fault.line,
            fault.id,
            fault.what
        )),
    }
}

/// The language a sheet is for: what its top says, or else its name.
fn language<'t>(tree: &'t Tree, sheet: &Area) -> Result<&'t Locale, String> {
    let said = sheet
        .remarks
        .iter()
        .find_map(|line| line.strip_prefix(LANGUAGE));
    let tag = said.unwrap_or(&sheet.name).trim();
    tree.locale(tag).ok_or_else(|| {
        if said.is_some() {
            format!("there is no {tag} to translate to: start it with new-language {tag}")
        } else {
            format!("it does not say its language: put \"### {LANGUAGE}ar\" at its top")
        }
    })
}

type New<'s> = HashMap<&'s str, &'s Entry>;

/// Words for terms of the glossary.
type Terms<'t> = Vec<(&'t str, String)>;

/// The word an entry gives for a term, `None` when it is left blank.
fn term<'t>(tree: &'t Tree, entry: &Entry) -> Result<Option<(&'t str, String)>, Fault> {
    let Some(term) = tree.english.glossary.asked(entry.id()) else {
        return Err(entry.fault("is not a term of locales/en/glossary.txt"));
    };
    if is_blank(&entry.message) {
        return Ok(None);
    }
    let plain = parts(&entry.message).all(|(attribute, pattern)| {
        let reading = Reading::of(pattern);
        attribute.is_none() && reading.wrong.is_empty() && reading.variables().is_empty()
    });
    match entry.words() {
        Some(words)
            if plain
                && !words.is_empty()
                && !words.contains(BLANK)
                && !words.contains(char::is_control) =>
        {
            Ok(Some((term, words)))
        }
        _ => Err(entry.fault("must be plain words, on one line")),
    }
}

/// Tells the entries to file from those to leave, and finds every fault.
fn sort<'t, 's>(
    tree: &'t Tree,
    locale: &Locale,
    sheet: &'s Area,
    applied: &mut Applied,
) -> Result<(New<'s>, Terms<'t>, Vec<Fault>), String> {
    let id = locale
        .id
        .as_ref()
        .ok_or_else(|| format!("{} is not a language tag", locale.tag))?;
    let forms = forms(id);
    let have: New<'_> = locale
        .entries()
        .map(|(_, entry)| (entry.id(), entry))
        .collect();
    let english: HashMap<&str, (&Area, &Entry)> = tree
        .english
        .entries()
        .map(|(area, entry)| (entry.id(), (area, entry)))
        .collect();
    let mut new = New::new();
    let mut terms = Terms::new();
    let mut faults = sheet.faults.clone();
    let mut lines: HashMap<&str, usize> = HashMap::new();
    for entry in &sheet.entries {
        let id = entry.id();
        if let Some(first) = lines.insert(id, entry.line) {
            faults.push(entry.fault(format!("is in the sheet twice, first on line {first}")));
            continue;
        }
        if id.starts_with(ASKED) {
            match term(tree, entry) {
                Ok(None) => applied.blank += 1,
                Ok(Some((term, words))) if locale.glossary.word(term) == Some(&words) => {
                    applied.same += 1;
                }
                Ok(Some(filled)) => terms.push(filled),
                Err(fault) => faults.push(fault),
            }
            continue;
        }
        let Some(&(area, english)) = english.get(id) else {
            faults.push(entry.fault("is not a message: English has no such id"));
            continue;
        };
        if area.name == SAMPLE {
            faults.push(entry.fault("is only for tests and is not translated"));
            continue;
        }
        if is_blank(&entry.message) {
            applied.blank += 1;
            continue;
        }
        let current = fingerprint(&english.message);
        let fact = area.name == FACTS;
        if !fact && entry.made_from().is_some_and(|from| from != current) {
            applied.outdated.push(id.to_owned());
            continue;
        }
        let mut wrong = judge(&english.message, &entry.message, &forms);
        // One that could not be read is told of already, not as missing.
        wrong.retain(|(attribute, _)| {
            attribute.as_ref().is_none_or(|name| {
                let told = format!("its .{name} ");
                !sheet
                    .faults
                    .iter()
                    .any(|fault| fault.id == id && fault.what.starts_with(&told))
            })
        });
        let sound = wrong.is_empty();
        faults.extend(wrong.into_iter().map(|(attribute, what)| Fault {
            line: entry.line_of(attribute.as_deref()),
            id: id.to_owned(),
            what,
        }));
        if sound {
            faults.extend(wrong_fact(entry));
        }
        let same = have.get(id).is_some_and(|have| {
            canonical(&have.message) == canonical(&entry.message)
                && (fact || have.made_from() == Some(&current))
        });
        if same {
            applied.same += 1;
        } else {
            new.insert(id, entry);
        }
    }
    let filed = |id: &str| {
        let current = |entry: &&Entry| {
            english
                .get(id)
                .is_some_and(|(_, one)| entry.made_from() == Some(&fingerprint(&one.message)))
        };
        new.get(id)
            .copied()
            .or_else(|| have.get(id).copied().filter(current))
    };
    for (one, other) in alike(tree, filed) {
        // The fault is that of the one in the sheet, whichever it is.
        if new.contains_key(one.id()) {
            faults.push(one.fault(apart::fault(other.id())));
        } else if new.contains_key(other.id()) {
            faults.push(other.fault(apart::fault(one.id())));
        }
    }
    // A sheet for a new language has the direction filled in already. By
    // itself that is no answer.
    let named = have.contains_key(NAME) || new.contains_key(NAME);
    if !named {
        if new.keys().all(|id| *id == DIRECTION) {
            new.clear();
        } else {
            faults.push(Fault {
                line: lines.get(NAME).copied().unwrap_or(1),
                id: NAME.to_owned(),
                what: "must be filled in: the language has no name to be picked by".to_owned(),
            });
        }
    } else if !new.is_empty() {
        for (id, choice) in [(DIRECTION, "ltr or rtl"), (DECIMAL, "a point or a comma")] {
            if !have.contains_key(id) && !new.contains_key(id) {
                faults.push(Fault {
                    line: lines.get(id).copied().unwrap_or(1),
                    id: id.to_owned(),
                    what: format!("must be filled in: {choice}"),
                });
            }
        }
    }
    faults.sort_by_key(|fault| fault.line);
    applied.written = new.len() + terms.len();
    Ok((new, terms, faults))
}

/// What is wrong with a direction or a decimal sign that is not one of the
/// two there are.
pub(crate) fn wrong_fact(entry: &Entry) -> Option<Fault> {
    let said = entry.words();
    match (entry.id(), said.as_deref()) {
        (DIRECTION, Some("ltr" | "rtl")) | (DECIMAL, Some("." | ",")) => None,
        (DIRECTION, _) => Some(entry.fault("must be ltr or rtl")),
        (DECIMAL, _) => Some(entry.fault("must be a point or a comma")),
        _ => None,
    }
}

/// An area's file with the new entries in it, in the English order.
fn file(
    english: &Area,
    locale: &Locale,
    new: &New<'_>,
    applied: &mut Applied,
) -> Result<(PathBuf, String), String> {
    let old = locale.area(&english.name);
    let mut blocks = Vec::new();
    if let Some(remarks) = old.map(|area| &area.remarks).filter(|all| !all.is_empty()) {
        // With one # it would become the first message's own.
        let lines = remarks
            .iter()
            .map(|line| format!("### {line}").trim_end().to_owned() + "\n");
        blocks.push(lines.collect::<String>());
    }
    let mut expected = Vec::new();
    for wanted in &english.entries {
        let before = old.and_then(|area| area.entry(wanted.id()));
        let fresh = new.get(wanted.id()).copied();
        let Some(entry) = fresh.or(before) else {
            continue;
        };
        let mut block = String::new();
        for line in before.into_iter().flat_map(Entry::remarks) {
            block.push_str(format!("# {line}").trim_end());
            block.push('\n');
        }
        let made_from = if fresh.is_some() && english.name != FACTS {
            Some(fingerprint(&wanted.message))
        } else {
            entry.made_from().map(str::to_owned)
        };
        if let Some(made_from) = &made_from {
            block.push_str(&format!("# {}\n", mark(made_from)));
        }
        block.push_str(&written(&entry.message));
        blocks.push(block);
        expected.push((wanted.id(), made_from, canonical(&entry.message)));
    }
    if let Some(old) = old {
        let gone = old
            .entries
            .iter()
            .filter(|entry| english.entry(entry.id()).is_none());
        applied
            .dropped
            .extend(gone.map(|entry| entry.id().to_owned()));
    }
    let path = locale.path.join(format!("{}.ftl", english.name));
    let text = blocks.join("\n");
    // Some words mean something else at the start of a line. Nothing is
    // written that does not read back as it was handed in.
    let back = Area::read(&english.name, &path, &text);
    let lost = expected.iter().find(|(id, made_from, words)| {
        back.entry(id).is_none_or(|entry| {
            entry.made_from() != made_from.as_deref() || canonical(&entry.message) != *words
        })
    });
    if let Some((id, ..)) = lost {
        return Err(format!(
            "{id} does not read back as it was written: put a line's first [ * or . in quotes, \
             as in {{ \"[\" }}"
        ));
    }
    Ok((path, text))
}

/// Writes all the files beside their places first, so that a full disk or a
/// refused folder leaves the old ones as they were.
fn write(files: &[(PathBuf, String)]) -> Result<(), String> {
    let beside = |path: &Path| {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        path.with_file_name(format!(".{name}.new"))
    };
    let fail = |path: &Path, error: std::io::Error| {
        for (path, _) in files {
            // Those not made yet, or already in place, are not there.
            let _ = fs::remove_file(beside(path));
        }
        format!("{}: {error}", path.display())
    };
    for (path, text) in files {
        fs::write(beside(path), text).map_err(|error| fail(path, error))?;
    }
    for (path, _) in files {
        fs::rename(beside(path), path).map_err(|error| fail(path, error))?;
    }
    Ok(())
}
