//! The words still written into the desktop's code. `tools/i18n/literals`
//! has a list for each source file, which may only get shorter: new words are
//! messages from the start.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::code::{Code, EXEMPT, Literal};
use crate::tree::{listed, optional};

/// What to do with the lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Change {
    /// Take off what is gone from the code.
    Shrink,
    /// Make them what the code has today.
    AddAll,
}

/// How often each literal occurs. A second "Cancel" is a new literal too.
type Counts = BTreeMap<String, usize>;

/// The lists on disk, by the source file's path under `apps/desktop/src`.
#[derive(Debug)]
pub(crate) struct Lists {
    folder: PathBuf,
    files: BTreeMap<String, Counts>,
    /// The files whose lines are out of order, as after a merge.
    unsorted: Vec<String>,
}

impl Lists {
    /// Reads the lists. No folder is no lists.
    pub(crate) fn open(folder: &Path) -> Result<Self, String> {
        let mut lists = Self {
            folder: folder.to_owned(),
            files: BTreeMap::new(),
            unsorted: Vec::new(),
        };
        let mut folders = vec![(String::new(), folder.to_owned())];
        while let Some((above, folder)) = folders.pop() {
            if !folder.is_dir() {
                continue;
            }
            for (name, path) in listed(&folder)? {
                if path.is_dir() {
                    folders.push((format!("{above}{name}/"), path));
                } else if let Some(name) = name.strip_suffix(".txt") {
                    lists.read(&format!("{above}{name}.rs"), &path)?;
                }
            }
        }
        Ok(lists)
    }

    fn read(&mut self, name: &str, path: &Path) -> Result<(), String> {
        let text = optional(path)?.unwrap_or_default();
        let lines: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
        if !lines.is_sorted() {
            self.unsorted.push(name.to_owned());
        }
        let counts = self.files.entry(name.to_owned()).or_default();
        for line in lines {
            *counts.entry(line.to_owned()).or_default() += 1;
        }
        Ok(())
    }

    /// How many literals are listed.
    pub(crate) fn count(&self) -> usize {
        self.files.values().flat_map(BTreeMap::values).sum()
    }

    pub(crate) fn files(&self) -> usize {
        self.files.len()
    }

    /// Brings the lists in line with the code, and says how many literals
    /// were added and removed.
    pub(crate) fn update(&mut self, code: &Code, change: Change) -> Result<(usize, usize), String> {
        let mut found: BTreeMap<String, Counts> = code
            .desktop
            .iter()
            .map(|(name, source)| (name.clone(), counts(&source.literals)))
            .collect();
        if change == Change::Shrink {
            for (name, counts) in &mut found {
                let list = self.files.get(name);
                counts.retain(|line, count| {
                    let listed = list.and_then(|list| list.get(line)).copied();
                    *count = (*count).min(listed.unwrap_or(0));
                    *count > 0
                });
            }
        }
        found.retain(|_, counts| !counts.is_empty());
        let added = beyond(&found, &self.files);
        let removed = beyond(&self.files, &found);
        for name in self.files.keys().filter(|name| !found.contains_key(*name)) {
            let path = self.path(name);
            fs::remove_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        }
        for (name, counts) in &found {
            if self.files.get(name) == Some(counts) && !self.unsorted.contains(name) {
                continue;
            }
            let path = self.path(name);
            let fail = |error: std::io::Error| format!("{}: {error}", path.display());
            if let Some(folder) = path.parent() {
                fs::create_dir_all(folder).map_err(fail)?;
            }
            let mut text = String::new();
            for (line, count) in counts {
                for _ in 0..*count {
                    text.push_str(line);
                    text.push('\n');
                }
            }
            fs::write(&path, text).map_err(fail)?;
        }
        self.files = found;
        self.unsorted.clear();
        Ok((added, removed))
    }

    /// The list of a source file.
    fn path(&self, name: &str) -> PathBuf {
        self.folder.join(name).with_extension("txt")
    }
}

/// How many literals `one` has that `other` lacks.
fn beyond(one: &BTreeMap<String, Counts>, other: &BTreeMap<String, Counts>) -> usize {
    one.iter()
        .flat_map(|(name, counts)| {
            let list = other.get(name);
            counts.iter().map(move |(line, count)| {
                let there = list.and_then(|list| list.get(line)).copied();
                count.saturating_sub(there.unwrap_or(0))
            })
        })
        .sum()
}

fn counts(literals: &[Literal]) -> Counts {
    let mut counts = Counts::new();
    for literal in literals {
        *counts.entry(line_of(&literal.text)).or_default() += 1;
    }
    counts
}

/// The literal as one line of a list.
fn line_of(text: &str) -> String {
    let mut line = String::new();
    for letter in text.chars() {
        // A list keeps the spaces at the ends of its lines, except in an
        // editor that trims them.
        match letter {
            '\\' => line.push_str("\\\\"),
            _ if letter.is_control() => line.extend(letter.escape_default()),
            _ => line.push(letter),
        }
    }
    let trimmed = line.trim();
    if trimmed.len() == line.len() {
        line
    } else {
        format!("\"{line}\"")
    }
}

/// What is wrong, a line each.
pub(crate) fn check(code: &Code, lists: &Lists) -> Vec<String> {
    let mut errors = Vec::new();
    let nothing = Counts::new();
    let mut known: Vec<&str> = Vec::new();
    for (name, source) in &code.desktop {
        known.push(name);
        let path = &source.path;
        for line in &source.unexplained {
            errors.push(format!(
                "{path}:{line}: say why after \"// {EXEMPT}\", as in \"// {EXEMPT}: a font's name\""
            ));
        }
        let list = lists.files.get(name).unwrap_or(&nothing);
        let found = counts(&source.literals);
        for (words, count) in &found {
            let listed = list.get(words).copied().unwrap_or(0);
            if *count <= listed {
                continue;
            }
            let lines: Vec<String> = source
                .literals
                .iter()
                .filter(|literal| line_of(&literal.text) == *words)
                .map(|literal| literal.line.to_string())
                .collect();
            let place = if listed == 0 {
                "is new text in the code".to_owned()
            } else {
                format!("is written {count} times, and {listed} of them are old")
            };
            errors.push(format!(
                "{path}:{}: \"{words}\" {place}: add it to crates/i18n/locales/en and ask for \
                 it with t!, or write \"// {EXEMPT}: \" and the reason on its line or the one \
                 above (crates/i18n/README.md)",
                lines.join(", ")
            ));
        }
        errors.extend(gone(path, list, &found));
    }
    for (name, list) in &lists.files {
        if !known.contains(&name.as_str()) {
            errors.extend(gone(name, list, &nothing));
        }
    }
    for name in &lists.unsorted {
        errors.push(format!(
            "{}: is not in order: cargo run -p i18n -- literals --shrink",
            lists.path(name).display()
        ));
    }
    errors
}

/// The listed literals that the code no longer has.
fn gone(path: &str, list: &Counts, found: &Counts) -> Vec<String> {
    list.iter()
        .filter(|(words, count)| found.get(*words).copied().unwrap_or(0) < **count)
        .map(|(words, _)| {
            format!(
                "{path}: \"{words}\" is gone from the code, so take it off the list: \
                 cargo run -p i18n -- literals --shrink"
            )
        })
        .collect()
}
