//! The language folders on disk, read with the line each message is on.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use fluent_syntax::ast;
use fluent_syntax::parser::{self, ParserError};
use unic_langid::LanguageIdentifier;

use crate::glossary::Glossary;
use crate::pattern::{Message, Reading, fingerprint, parts};

/// The area in which a language names itself. Each language writes its own
/// facts there, so they are never stale.
pub(crate) const FACTS: &str = "language";
pub(crate) const NAME: &str = "language-name";
pub(crate) const DIRECTION: &str = "language-direction";
pub(crate) const DECIMAL: &str = "language-decimal";

/// What a language says about itself, in the order it is written.
pub(crate) const SAID: [&str; 3] = [NAME, DIRECTION, DECIMAL];

/// The area only the crate's own tests use. It is not translated.
pub(crate) const SAMPLE: &str = "sample";

/// Starts the comment line that says which English a translation is of.
const MADE_FROM: &str = "en: ";

/// Something wrong with one message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Fault {
    pub(crate) line: usize,
    pub(crate) id: String,
    pub(crate) what: String,
}

/// One message in a file.
#[derive(Clone, Debug)]
pub(crate) struct Entry {
    pub(crate) line: usize,
    /// The lines of the comment above it.
    pub(crate) note: Vec<String>,
    /// The message without that comment.
    pub(crate) message: Message,
    attributes: Vec<(String, usize)>,
}

impl Entry {
    pub(crate) fn id(&self) -> &str {
        &self.message.id.name
    }

    /// The line of an attribute, or of the message.
    pub(crate) fn line_of(&self, attribute: Option<&str>) -> usize {
        self.attributes
            .iter()
            .find(|(name, _)| Some(name.as_str()) == attribute)
            .map_or(self.line, |(_, line)| *line)
    }

    /// The fingerprint of the English it was made from.
    pub(crate) fn made_from(&self) -> Option<&str> {
        self.note.iter().find_map(|line| made_from(line))
    }

    /// The comment without the fingerprint.
    pub(crate) fn remarks(&self) -> impl Iterator<Item = &String> {
        self.note.iter().filter(|line| made_from(line).is_none())
    }

    /// What it says where there is no choice in it.
    pub(crate) fn words(&self) -> Option<String> {
        let (_, value) = parts(&self.message).next()?;
        let reading = Reading::of(value);
        reading
            .paths
            .first()
            .map(|path| path.text.trim().to_owned())
    }

    pub(crate) fn fault(&self, what: impl Into<String>) -> Fault {
        Fault {
            line: self.line,
            id: self.id().to_owned(),
            what: what.into(),
        }
    }
}

fn made_from(line: &str) -> Option<&str> {
    let hash = line.strip_prefix(MADE_FROM)?.trim_end();
    let sound = hash.len() == 8 && hash.bytes().all(|byte| byte.is_ascii_hexdigit());
    sound.then_some(hash)
}

/// The comment line for a translation of the English with this fingerprint.
pub(crate) fn mark(fingerprint: &str) -> String {
    format!("{MADE_FROM}{fingerprint}")
}

/// One `.ftl` file.
#[derive(Debug)]
pub(crate) struct Area {
    /// The file's name without `.ftl`.
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) entries: Vec<Entry>,
    /// The comments that belong to no message, by line.
    pub(crate) remarks: Vec<String>,
    /// What could not be read.
    pub(crate) faults: Vec<Fault>,
}

impl Area {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let name = path
            .file_stem()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("{} is not named in Unicode", path.display()))?;
        let text =
            fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(Self::read(name, path, &text))
    }

    pub(crate) fn read(name: &str, path: &Path, text: &str) -> Self {
        // A checkout on Windows may have changed the line ends, and an editor
        // there may have put a mark in front.
        let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
        // The parser gives no positions, but its slices lie in the text. The
        // second reading owns its words and has the same entries.
        let (slices, errors) = parsed(parser::parse(text.as_str()));
        let (owned, _) = parsed(parser::parse(text.clone()));
        let lines = Lines::of(&text);
        let mut area = Self {
            name: name.to_owned(),
            path: path.to_owned(),
            entries: Vec::new(),
            remarks: Vec::new(),
            faults: Vec::new(),
        };
        let mut errors = errors.iter();
        for (slice, entry) in slices.body.into_iter().zip(owned.body) {
            match (slice, entry) {
                (ast::Entry::Message(slice), ast::Entry::Message(mut message)) => {
                    let note = message.comment.take().map(|comment| comment.content);
                    area.entries.push(Entry {
                        line: lines.at(slice.id.name),
                        note: note.unwrap_or_default(),
                        message,
                        attributes: slice
                            .attributes
                            .iter()
                            .map(|one| (one.id.name.to_owned(), lines.at(one.id.name)))
                            .collect(),
                    });
                }
                (ast::Entry::Term(slice), _) => area.faults.push(Fault {
                    line: lines.at(slice.id.name),
                    id: format!("-{}", slice.id.name),
                    what: "is a term, which has no English to fall back to: \
                           write the words out in each message"
                        .to_owned(),
                }),
                (ast::Entry::Junk { content }, _) => {
                    let before = area.entries.last().map(Entry::id);
                    let fault = damaged(content, errors.next(), before, &lines);
                    area.faults.push(fault);
                }
                (
                    _,
                    ast::Entry::Comment(comment)
                    | ast::Entry::GroupComment(comment)
                    | ast::Entry::ResourceComment(comment),
                ) => area.remarks.extend(comment.content),
                _ => {}
            }
        }
        area
    }

    pub(crate) fn entry(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|entry| entry.id() == id)
    }
}

type Parsed<S> = (ast::Resource<S>, Vec<ParserError>);

fn parsed<S>(result: Result<ast::Resource<S>, Parsed<S>>) -> Parsed<S> {
    match result {
        Ok(sound) => (sound, Vec::new()),
        Err(damaged) => damaged,
    }
}

/// Says what is wrong with a stretch the parser gave up on.
fn damaged(
    content: &str,
    error: Option<&ParserError>,
    before: Option<&str>,
    lines: &Lines<'_>,
) -> Fault {
    use parser::ErrorKind;
    let start = content.trim_start();
    let named = start
        .split_once('=')
        .map(|(name, rest)| (name.trim(), rest.trim()));
    // An attribute with no words comes loose from its message.
    if let Some((name, rest)) = named
        && let Some(attribute) = name.strip_prefix('.')
    {
        let what = if rest.is_empty() {
            format!("its .{attribute} is empty")
        } else {
            format!("its .{attribute} cannot be read")
        };
        return Fault {
            line: lines.at(start),
            id: before.unwrap_or("?").to_owned(),
            what,
        };
    }
    let id = match named {
        Some((name, _)) if !name.is_empty() && !name.contains(char::is_whitespace) => name,
        _ => "?",
    };
    let (line, what) = match error {
        None => (lines.at(start), "cannot be read".to_owned()),
        Some(error) => match &error.kind {
            ErrorKind::ExpectedMessageField { .. } => (lines.at(start), "is empty".to_owned()),
            ErrorKind::MissingValue => (
                lines.at_end(error.pos.start),
                "has a form with no words".to_owned(),
            ),
            ErrorKind::MissingDefaultVariant => (
                lines.at(start),
                "has a choice with no default: put a * before [other]".to_owned(),
            ),
            kind => (
                lines.at_byte(error.pos.start),
                format!("cannot be read: {kind}"),
            ),
        },
    };
    Fault {
        line,
        id: id.to_owned(),
        what,
    }
}

/// Tells the line of a place in a text.
struct Lines<'t> {
    text: &'t str,
    /// Where each line starts.
    starts: Vec<usize>,
}

impl<'t> Lines<'t> {
    fn of(text: &'t str) -> Self {
        let after = text.match_indices('\n').map(|(at, _)| at + 1);
        Self {
            text,
            starts: [0].into_iter().chain(after).collect(),
        }
    }

    /// The line of a slice of the text.
    fn at(&self, slice: &str) -> usize {
        let start = slice.as_ptr().addr();
        self.at_byte(start.saturating_sub(self.text.as_ptr().addr()))
    }

    /// The line of the last thing written before a place.
    fn at_end(&self, byte: usize) -> usize {
        let before = self.text.get(..byte).unwrap_or(self.text).trim_end();
        self.at_byte(before.len().saturating_sub(1))
    }

    fn at_byte(&self, byte: usize) -> usize {
        self.starts.partition_point(|start| *start <= byte)
    }
}

/// One language's folder.
#[derive(Debug)]
pub(crate) struct Locale {
    pub(crate) tag: String,
    /// The folder's name as a language, when it is one.
    pub(crate) id: Option<LanguageIdentifier>,
    pub(crate) path: PathBuf,
    pub(crate) areas: Vec<Area>,
    pub(crate) glossary: Glossary,
}

impl Locale {
    fn open(tag: &str, path: &Path) -> Result<Self, String> {
        let mut areas = Vec::new();
        for (name, path) in listed(path)? {
            if name.ends_with(".ftl") && path.is_file() {
                areas.push(Area::open(&path)?);
            }
        }
        Ok(Self {
            tag: tag.to_owned(),
            id: tag.parse().ok(),
            path: path.to_owned(),
            areas,
            glossary: Glossary::open(&path.join("glossary.txt"))?,
        })
    }

    pub(crate) fn area(&self, name: &str) -> Option<&Area> {
        self.areas.iter().find(|area| area.name == name)
    }

    /// Every message, with its file.
    pub(crate) fn entries(&self) -> impl Iterator<Item = (&Area, &Entry)> {
        self.areas
            .iter()
            .flat_map(|area| area.entries.iter().map(move |entry| (area, entry)))
    }

    /// The language's name for itself, or its tag.
    pub(crate) fn name(&self) -> String {
        self.area(FACTS)
            .and_then(|area| area.entry(NAME))
            .and_then(Entry::words)
            .unwrap_or_else(|| self.tag.clone())
    }

    /// What keeps the files from being read as they are meant: damage, ids
    /// written twice, and messages in the wrong file.
    pub(crate) fn damage(&self) -> Vec<(&Path, Fault)> {
        let mut faults = Vec::new();
        let mut seen: HashMap<&str, (&Area, usize)> = HashMap::new();
        for area in &self.areas {
            let path = area.path.as_path();
            faults.extend(area.faults.iter().map(|fault| (path, fault.clone())));
            for entry in &area.entries {
                let id = entry.id();
                if !belongs(id, &area.name) {
                    let what = format!(
                        "is in {}.ftl, so its id must start with \"{}-\"",
                        area.name, area.name
                    );
                    faults.push((path, entry.fault(what)));
                }
                if let Some((first, line)) = seen.get(id) {
                    let what = format!("is written twice, first in {}.ftl:{line}", first.name);
                    faults.push((path, entry.fault(what)));
                } else {
                    seen.insert(id, (area, entry.line));
                }
            }
        }
        faults
    }
}

/// Whether a message with this id goes in the area's file.
pub(crate) fn belongs(id: &str, area: &str) -> bool {
    id.strip_prefix(area)
        .is_some_and(|rest| rest.len() > 1 && rest.starts_with('-'))
}

/// All the languages.
#[derive(Debug)]
pub(crate) struct Tree {
    pub(crate) english: Locale,
    pub(crate) others: Vec<Locale>,
}

impl Tree {
    pub(crate) fn open(locales: &Path) -> Result<Self, String> {
        let mut english = None;
        let mut others = Vec::new();
        for (tag, path) in listed(locales)? {
            if !path.is_dir() {
                continue;
            }
            let locale = Locale::open(&tag, &path)?;
            if tag == "en" {
                english = Some(locale);
            } else {
                others.push(locale);
            }
        }
        let english = english
            .filter(|english| !english.areas.is_empty())
            .ok_or_else(|| format!("no English in {}", locales.display()))?;
        Ok(Self { english, others })
    }

    /// The language with this tag, whatever its case.
    pub(crate) fn locale(&self, tag: &str) -> Option<&Locale> {
        self.others
            .iter()
            .find(|locale| locale.tag.eq_ignore_ascii_case(tag))
    }

    /// The English messages that are translated, in the order they are
    /// written, without the facts and the samples.
    pub(crate) fn wanted(&self) -> impl Iterator<Item = &Entry> {
        self.english
            .entries()
            .filter(|(area, _)| area.name != FACTS && area.name != SAMPLE)
            .map(|(_, entry)| entry)
    }

    /// Where `locale` stands against today's English.
    pub(crate) fn standing<'t>(&'t self, locale: &'t Locale) -> Standing<'t> {
        let have: HashMap<&str, (&Area, &Entry)> = locale
            .entries()
            .map(|(area, entry)| (entry.id(), (area, entry)))
            .collect();
        let mut standing = Standing::default();
        let mut known: Vec<&str> = SAID.to_vec();
        for english in self.wanted() {
            known.push(english.id());
            standing.total += 1;
            let Some(&(area, entry)) = have.get(english.id()) else {
                standing.missing.push(english);
                continue;
            };
            let pair = Pair {
                english,
                area,
                entry,
            };
            if entry.made_from() == Some(&fingerprint(&english.message)) {
                standing.current.push(pair);
            } else {
                standing.stale.push(pair);
            }
        }
        let known: HashSet<&str> = known.into_iter().collect();
        standing.unused = locale
            .entries()
            .filter(|(_, entry)| !known.contains(entry.id()))
            .map(|(_, entry)| entry)
            .collect();
        standing
    }
}

/// An English message and its translation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pair<'t> {
    pub(crate) english: &'t Entry,
    /// The translation, and the file it is in.
    pub(crate) entry: &'t Entry,
    pub(crate) area: &'t Area,
}

/// One language against today's English.
#[derive(Debug, Default)]
pub(crate) struct Standing<'t> {
    pub(crate) total: usize,
    pub(crate) missing: Vec<&'t Entry>,
    /// Translations of other English than today's.
    pub(crate) stale: Vec<Pair<'t>>,
    pub(crate) current: Vec<Pair<'t>>,
    /// Translations of messages that English no longer has.
    pub(crate) unused: Vec<&'t Entry>,
}

/// What a folder holds by name, sorted, without hidden entries.
pub(crate) fn listed(folder: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let fail = |error: std::io::Error| format!("{}: {error}", folder.display());
    let mut all = Vec::new();
    for entry in fs::read_dir(folder).map_err(fail)? {
        let path = entry.map_err(fail)?.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            return Err(format!("{} is not named in Unicode", path.display()));
        };
        if !name.starts_with('.') {
            all.push((name.to_owned(), path));
        }
    }
    all.sort();
    Ok(all)
}

/// The text of a file, or `None` when there is none.
pub(crate) fn optional(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}
