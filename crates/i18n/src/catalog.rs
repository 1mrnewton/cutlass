//! The messages of every language, and how one is found.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock, PoisonError};

use fluent_bundle::concurrent::FluentBundle;
use fluent_bundle::{FluentArgs, FluentError, FluentResource, FluentValue};
use fluent_syntax::ast::Entry;
use unic_langid::LanguageIdentifier;

use crate::{Language, fold, plural, pseudo};

/// The file in which a language names itself, its direction and its decimal
/// sign.
const ABOUT: &str = "language.ftl";

/// How many wrong ids are kept. The ids come from our own code, so a count
/// past this means one is made from something else, and memory must not grow
/// with it.
const MAX_WRONG: usize = 1024;

/// What a wrong id shows when it has no words of its own.
const NO_WORDS: &str = "Missing text";

/// One language's files.
#[derive(Clone)]
pub(crate) struct Folder {
    pub(crate) tag: Cow<'static, str>,
    pub(crate) files: Vec<(Cow<'static, str>, Cow<'static, str>)>,
    /// Whether to stretch and accent the words.
    pub(crate) pseudo: bool,
}

impl Folder {
    /// A folder as the build script wrote it down.
    pub(crate) fn embedded(
        (tag, files): &(&'static str, &'static [(&'static str, &'static str)]),
    ) -> Self {
        Self {
            tag: Cow::Borrowed(tag),
            files: files
                .iter()
                .map(|(name, text)| (Cow::Borrowed(*name), Cow::Borrowed(*text)))
                .collect(),
            pseudo: false,
        }
    }
}

/// What a language says of itself.
pub(crate) struct About {
    pub(crate) tag: String,
    pub(crate) name: String,
    pub(crate) rtl: bool,
    /// What stands between a number's whole part and its decimals.
    point: char,
    id: LanguageIdentifier,
}

/// A message, or one attribute of it. English decides which there are.
struct Message {
    id: String,
    attribute: Option<String>,
}

impl Message {
    /// The way code names it: `id` or `id.attribute`.
    fn key(&self) -> String {
        match &self.attribute {
            Some(attribute) => format!("{}.{attribute}", self.id),
            None => self.id.clone(),
        }
    }
}

/// One language, read.
struct Table {
    bundle: FluentBundle<FluentResource>,
    pseudo: bool,
    /// The words of each message with no variables, by slot. `None` when the
    /// language lacks it, or when it needs variables.
    plain: Vec<Option<Box<str>>>,
}

/// Why a language has no words for a message.
enum Lack {
    /// It is not translated.
    Untranslated,
    /// It is there and does not resolve. The words are what came out.
    Broken { why: String, words: String },
}

impl Table {
    fn words(&self, message: &Message, variables: &FluentArgs<'_>) -> Result<String, Lack> {
        let found = self
            .bundle
            .get_message(&message.id)
            .ok_or(Lack::Untranslated)?;
        let pattern = match &message.attribute {
            Some(name) => found.get_attribute(name).map(|attribute| attribute.value()),
            None => found.value(),
        }
        .ok_or(Lack::Untranslated)?;
        let mut errors = Vec::new();
        let words = self
            .bundle
            .format_pattern(pattern, Some(variables), &mut errors);
        let words = if self.pseudo {
            pseudo::bracket(&words)
        } else {
            words.into_owned()
        };
        if !errors.is_empty() {
            let why = listed(&errors);
            return Err(Lack::Broken { why, words });
        }
        if words.trim().is_empty() {
            let why = "it is blank".to_owned();
            return Err(Lack::Broken { why, words });
        }
        Ok(words)
    }
}

/// Every language, read when it is first needed.
pub(crate) struct Catalog {
    folders: Vec<Folder>,
    about: Vec<About>,
    /// The ones to offer: all but the pseudo-language.
    listed: Vec<Language>,
    messages: Vec<Message>,
    slots: HashMap<String, u32>,
    english: Table,
    /// The rest by language. English's own place stays empty.
    others: Vec<OnceLock<Table>>,
    /// What has been logged.
    told: Mutex<HashSet<String>>,
    /// The words shown for wrong ids.
    wrong: Mutex<HashMap<String, &'static str>>,
}

impl Catalog {
    /// Reads English and what each language says of itself.
    pub(crate) fn new(mut folders: Vec<Folder>) -> Self {
        folders.sort_by(|a, b| (a.tag != "en", &a.tag).cmp(&(b.tag != "en", &b.tag)));
        if folders.first().is_none_or(|first| first.tag != "en") {
            // The build script refuses this. Lookups then show their ids' words.
            folders.insert(
                0,
                Folder {
                    tag: Cow::Borrowed("en"),
                    files: Vec::new(),
                    pseudo: false,
                },
            );
        }
        folders.retain(|folder| match folder.tag.parse::<LanguageIdentifier>() {
            Ok(_) => true,
            Err(error) => {
                cutlass_logger::error!("{} is not a language tag: {error}", folder.tag);
                false
            }
        });
        let mut listed: Vec<Language> = Vec::new();
        for index in 0..folders.len() {
            listed.extend(u16::try_from(index).map(Language));
        }
        if cfg!(debug_assertions) {
            folders.push(Folder {
                tag: Cow::Borrowed(pseudo::TAG),
                files: folders[0].files.clone(),
                pseudo: true,
            });
        }
        let about: Vec<About> = folders.iter().map(introduce).collect();
        let (bundle, messages) = read(&folders[0], &about[0]);
        let slots = messages
            .iter()
            .zip(0_u32..)
            .map(|(message, slot)| (message.key(), slot))
            .collect();
        let none = FluentArgs::new();
        let mut english = Table {
            bundle,
            pseudo: false,
            plain: Vec::new(),
        };
        english.plain = messages
            .iter()
            // A failure here is most often a message with variables. The
            // tests try each with its variables, and a wrong one logs when
            // it is first shown.
            .map(|message| english.words(message, &none).ok().map(Into::into))
            .collect();
        Self {
            others: folders.iter().map(|_| OnceLock::new()).collect(),
            folders,
            about,
            listed,
            messages,
            slots,
            english,
            told: Mutex::default(),
            wrong: Mutex::default(),
        }
    }

    pub(crate) fn languages(&self) -> &[Language] {
        &self.listed
    }

    pub(crate) fn about(&self, language: Language) -> &About {
        // A `Language` only comes from this catalog, so English is never taken.
        self.about
            .get(usize::from(language.0))
            .unwrap_or(&self.about[0])
    }

    pub(crate) fn tagged(&self, tag: &str) -> Option<Language> {
        self.position(|about| about.tag.eq_ignore_ascii_case(tag))
    }

    fn position(&self, test: impl Fn(&About) -> bool) -> Option<Language> {
        let index = self.about.iter().position(test)?;
        u16::try_from(index).ok().map(Language)
    }

    pub(crate) fn choose(
        &self,
        forced: Option<&str>,
        setting: &str,
        system: &[String],
    ) -> Language {
        forced
            .and_then(|tag| self.tagged(tag))
            .or_else(|| self.tagged(setting))
            .or_else(|| system.iter().find_map(|tag| self.closest(tag)))
            .unwrap_or(Language::ENGLISH)
    }

    /// The language nearest to one the system names.
    fn closest(&self, tag: &str) -> Option<Language> {
        let wanted = system_tag(tag)?;
        if let Some(exact) = self.position(|about| about.id == wanted) {
            return Some(exact);
        }
        let language = wanted.language.as_str();
        if language == "zh" {
            // The script says which writing it is, and the region where it
            // does not.
            let traditional = match wanted.script {
                Some(script) => script.as_str() == "Hant",
                None => wanted
                    .region
                    .is_some_and(|region| matches!(region.as_str(), "TW" | "HK" | "MO")),
            };
            let nearest = if traditional { "zh-TW" } else { "zh-CN" };
            if let Some(nearest) = self.tagged(nearest) {
                return Some(nearest);
            }
        }
        self.position(|about| about.tag == language)
            .or_else(|| self.position(|about| about.id.language == wanted.language))
    }

    /// Where a message is, or `None` when English lacks it.
    pub(crate) fn slot(&self, key: &str) -> Option<u32> {
        self.slots.get(key).copied()
    }

    /// A message in English and in `language`.
    pub(crate) fn both(
        &'static self,
        language: Language,
        key: &str,
    ) -> (&'static str, &'static str) {
        let slot = self.slot(key);
        (
            self.text(Language::ENGLISH, slot, key),
            self.text(language, slot, key),
        )
    }

    /// Whether every word of `query` is in the message, in English or in
    /// `language`.
    pub(crate) fn matches(&'static self, language: Language, key: &str, query: &str) -> bool {
        let (english, shown) = self.both(language, key);
        fold::matches(&[english, shown], query)
    }

    /// The words of a message without variables.
    pub(crate) fn text(
        &'static self,
        language: Language,
        slot: Option<u32>,
        key: &str,
    ) -> &'static str {
        match slot.and_then(|slot| self.plain(language, slot)) {
            Some(words) => words,
            None => self.wrong(language, slot, key),
        }
    }

    /// The words of a message, or the English ones where the language lacks
    /// them. `None` when the message needs variables.
    pub(crate) fn plain(&self, language: Language, slot: u32) -> Option<&str> {
        let slot = usize::try_from(slot).ok()?;
        self.table(language)
            .plain
            .get(slot)
            .and_then(Option::as_deref)
            .or_else(|| self.english.plain.get(slot).and_then(Option::as_deref))
    }

    /// The words of a message with its variables filled in.
    pub(crate) fn format(
        &self,
        language: Language,
        slot: Option<u32>,
        key: &str,
        variables: &[(&str, FluentValue<'_>)],
    ) -> String {
        let Some((slot, message)) = slot.and_then(|slot| {
            let index = usize::try_from(slot).ok()?;
            Some((slot, self.messages.get(index)?))
        }) else {
            self.tell("en", key, "it is not in English");
            return own_words(key);
        };
        if let Some(words) = self.plain(language, slot) {
            return words.to_owned();
        }
        let arguments = |language: &About| {
            let mut arguments = FluentArgs::with_capacity(variables.len());
            for (name, value) in variables {
                let id = language.id.language.as_str();
                arguments.set(*name, plural::countable(id, language.point, value));
            }
            arguments
        };
        if language != Language::ENGLISH {
            match self
                .table(language)
                .words(message, &arguments(self.about(language)))
            {
                Ok(words) => return words,
                Err(Lack::Untranslated) => {}
                Err(Lack::Broken { why, .. }) => {
                    self.tell(&self.about(language).tag, key, &why);
                }
            }
        }
        match self.english.words(message, &arguments(&self.about[0])) {
            Ok(words) => words,
            Err(Lack::Broken { why, words }) => {
                self.tell("en", key, &why);
                // English with a hole in it says more than the id would.
                if words.trim().is_empty() {
                    own_words(key)
                } else {
                    words
                }
            }
            Err(Lack::Untranslated) => own_words(key),
        }
    }

    fn table(&self, language: Language) -> &Table {
        let index = usize::from(language.0);
        match (self.others.get(index), self.folders.get(index)) {
            (Some(table), Some(folder)) if language != Language::ENGLISH => {
                table.get_or_init(|| self.read(folder, self.about(language)))
            }
            _ => &self.english,
        }
    }

    /// Reads a language and resolves its messages without variables.
    fn read(&self, folder: &Folder, about: &About) -> Table {
        let (bundle, _) = read(folder, about);
        let mut table = Table {
            bundle,
            pseudo: folder.pseudo,
            plain: Vec::new(),
        };
        let none = FluentArgs::new();
        table.plain = self
            .messages
            .iter()
            .zip(&self.english.plain)
            .map(|(message, english)| {
                // English needs variables here, so this one waits for them.
                english.as_ref()?;
                match table.words(message, &none) {
                    Ok(words) => Some(words.into()),
                    Err(Lack::Untranslated) => None,
                    Err(Lack::Broken { why, .. }) => {
                        self.tell(&about.tag, &message.key(), &why);
                        None
                    }
                }
            })
            .collect();
        table
    }

    /// Words for an id that cannot be shown as it was asked for: one that
    /// English lacks, or one asked for without its variables. They are made
    /// once and kept for good, so that they can be handed out like any other.
    fn wrong(&self, language: Language, slot: Option<u32>, key: &str) -> &'static str {
        let kept = format!("{}/{key}", self.about(language).tag);
        let known = |wrong: &HashMap<String, &'static str>| wrong.get(&kept).copied();
        {
            let wrong = self.wrong.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(words) = known(&wrong) {
                return words;
            }
            if wrong.len() >= MAX_WRONG {
                return NO_WORDS;
            }
        }
        let words = self.format(language, slot, key, &[]);
        let mut wrong = self.wrong.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(words) = known(&wrong) {
            return words;
        }
        let words: &'static str = Box::leak(words.into_boxed_str());
        wrong.insert(kept, words);
        words
    }

    /// Logs what is wrong with a message, the first time.
    fn tell(&self, tag: &str, key: &str, why: &str) {
        let mut told = self.told.lock().unwrap_or_else(PoisonError::into_inner);
        if told.len() < MAX_WRONG && told.insert(format!("{tag}/{key}")) {
            cutlass_logger::error!("the {tag} text of {key} cannot be shown: {why}");
        }
    }

    /// How many messages have been logged as wrong.
    #[cfg(test)]
    pub(crate) fn told(&self) -> usize {
        self.told
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Every message's key.
    #[cfg(test)]
    pub(crate) fn keys(&self) -> impl Iterator<Item = String> + '_ {
        self.messages.iter().map(Message::key)
    }
}

/// Reads what a language says of itself from its one file, so that listing
/// the languages does not read them all.
fn introduce(folder: &Folder) -> About {
    let id: LanguageIdentifier = folder.tag.parse().unwrap_or_default();
    let mut about = About {
        tag: folder.tag.to_string(),
        name: folder.tag.to_string(),
        rtl: false,
        point: '.',
        id,
    };
    if folder.pseudo {
        pseudo::NAME.clone_into(&mut about.name);
        return about;
    }
    let only = Folder {
        tag: folder.tag.clone(),
        files: folder
            .files
            .iter()
            .filter(|(name, _)| name == ABOUT)
            .cloned()
            .collect(),
        pseudo: false,
    };
    let (bundle, _) = read(&only, &about);
    let table = Table {
        bundle,
        pseudo: false,
        plain: Vec::new(),
    };
    let line = |id: &str| {
        let message = Message {
            id: id.to_owned(),
            attribute: None,
        };
        table.words(&message, &FluentArgs::new()).ok()
    };
    if let Some(name) = line("language-name") {
        about.name = name;
    }
    about.rtl = line("language-direction").is_some_and(|direction| direction == "rtl");
    if let Some(point) = line("language-decimal").and_then(|sign| sign.chars().next()) {
        about.point = point;
    }
    about
}

/// Reads a language's files, keeping what is sound of a broken one, and lists
/// the messages in the order they are written.
fn read(folder: &Folder, about: &About) -> (FluentBundle<FluentResource>, Vec<Message>) {
    let mut bundle = FluentBundle::new_concurrent(vec![about.id.clone()]);
    // Invisible marks that keep a file name from reordering the line it is
    // in. A left-to-right language's strings stay as they were written.
    bundle.set_use_isolating(about.rtl);
    bundle.set_formatter(Some(plural::digits));
    if folder.pseudo {
        bundle.set_transform(Some(pseudo::accent));
    }
    let mut messages = Vec::new();
    let mut seen = HashSet::new();
    for (name, text) in &folder.files {
        let resource = match FluentResource::try_new(text.clone().into_owned()) {
            Ok(resource) => resource,
            Err((resource, errors)) => {
                cutlass_logger::error!("{}/{name} is damaged: {}", folder.tag, listed(&errors));
                resource
            }
        };
        for entry in resource.entries() {
            let Entry::Message(message) = entry else {
                continue;
            };
            let id = message.id.name;
            if !seen.insert(id.to_owned()) {
                continue;
            }
            if message.value.is_some() {
                messages.push(Message {
                    id: id.to_owned(),
                    attribute: None,
                });
            }
            messages.extend(message.attributes.iter().map(|attribute| Message {
                id: id.to_owned(),
                attribute: Some(attribute.id.name.to_owned()),
            }));
        }
        if let Err(errors) = bundle.add_resource(resource) {
            let errors: Vec<FluentError> = errors;
            cutlass_logger::error!("{}/{name}: {}", folder.tag, listed(&errors));
        }
    }
    (bundle, messages)
}

fn listed(errors: &[impl ToString]) -> String {
    let errors: Vec<String> = errors.iter().map(ToString::to_string).collect();
    errors.join("; ")
}

/// A system's language tag, read. Systems write `pt_BR.UTF-8`,
/// `ar-EG-u-nu-latn` and, for Indonesian on an older Android, `in`.
fn system_tag(tag: &str) -> Option<LanguageIdentifier> {
    let tag = tag.split(['.', '@']).next()?;
    let mut parts: Vec<&str> = tag
        .split(['-', '_'])
        .enumerate()
        // A single letter starts an extension, which names no language.
        .take_while(|(index, part)| *index == 0 || part.len() > 1)
        .map(|(_, part)| part)
        .collect();
    if let Some(language) = parts.first_mut()
        && language.eq_ignore_ascii_case("in")
    {
        *language = "id";
    }
    parts.join("-").parse().ok()
}

/// The words in an id, without its area: `menu-save-as` reads "Save as".
fn own_words(key: &str) -> String {
    let rest = key.split_once('-').map_or(key, |(_, rest)| rest);
    let words: Vec<&str> = rest
        .split(['-', '_', '.', ' '])
        .filter(|word| !word.is_empty())
        .collect();
    let words = words.join(" ");
    let mut letters = words.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => NO_WORDS.to_owned(),
    }
}
