//! Sheets: what one language still needs, for a person or an agent to fill in.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use fluent_syntax::ast::{self, Expression, InlineExpression, PatternElement, Variant, VariantKey};
use fluent_syntax::serializer::serialize;
use unic_langid::CharacterDirection;

use crate::glossary::{self, Glossary, uses};
use crate::pattern::{
    BLANK, Key, Message, Pattern, Reading, Select, canonical, fingerprint, is_blank, parts,
};
use crate::plurals::{Form, forms, listed};
use crate::tree::{Area, DIRECTION, Entry, FACTS, Locale, NAME, Tree, mark};

/// Starts the line at the top that says which language a sheet is for.
pub(crate) const LANGUAGE: &str = "Language: ";

const RULES: &str = "\
### Write the translation in place of each ____ and leave the rest. What you
### leave as ____ is skipped and comes back in the next sheet.
###
### - Keep every variable, such as { $name }, but put it where your language
###   wants it. A form that only one number takes may leave the number out.
### - Fill in every plural form that is listed, and add none.
### - Keep markup, addresses, key glyphs and file formats as they are, and end
###   with … where the English does.
### - Use the glossary's words, and the same word for the same thing.
### - A line that starts with [ * or . needs { \"[\" } for its first character.
###
### Then hand the file back:
###
###     cargo run -p i18n -- apply FILE
";

pub(crate) struct Sheet {
    pub(crate) text: String,
    /// How many messages and glossary words it asks for.
    pub(crate) count: usize,
}

/// The sheet for `locale`, or `None` when it lacks nothing.
pub(crate) fn sheet(tree: &Tree, locale: &Locale) -> Result<Option<Sheet>, String> {
    let id = locale
        .id
        .as_ref()
        .ok_or_else(|| format!("{} is not a language tag", locale.tag))?;
    let forms = forms(id);
    let standing = tree.standing(locale);
    let mut entries = facts(tree, locale);
    entries.extend(terms(tree, locale));
    let missing = standing.missing.iter().map(|english| (english.id(), None));
    let stale = standing.stale.iter();
    let needed: HashMap<&str, Option<&Entry>> = missing
        .chain(stale.map(|pair| (pair.entry.id(), Some(pair.entry))))
        .collect();
    for english in tree.wanted() {
        if let Some(old) = needed.get(english.id()) {
            entries.push(request(english, *old, &forms, tree, &locale.glossary));
        }
    }
    let count = entries.len();
    if entries.is_empty() {
        return Ok(None);
    }
    let name = locale.name();
    let title = if name == locale.tag {
        String::new()
    } else {
        format!("### {name}\n")
    };
    let text = format!(
        "### {LANGUAGE}{}\n{title}###\n{RULES}\n{}",
        locale.tag,
        entries.join("\n")
    );
    Ok(Some(Sheet { text, count }))
}

/// What the language has not said about itself.
fn facts(tree: &Tree, locale: &Locale) -> Vec<String> {
    let told = locale.area(FACTS);
    let mut asked = Vec::new();
    for id in [NAME, DIRECTION] {
        if told.is_some_and(|area| area.entry(id).is_some()) {
            continue;
        }
        let rtl = locale
            .id
            .as_ref()
            .is_some_and(|id| id.character_direction() == CharacterDirection::RTL);
        let value = match id {
            DIRECTION if rtl => "rtl",
            DIRECTION => "ltr",
            _ => BLANK,
        };
        let note = tree
            .english
            .area(FACTS)
            .and_then(|area| area.entry(id))
            .map(|entry| comment(&entry.note.join("\n")))
            .unwrap_or_default();
        asked.push(format!("{note}{id} = {value}\n"));
    }
    asked
}

/// The words the language's glossary lacks. They come before the messages that
/// are to use them.
fn terms(tree: &Tree, locale: &Locale) -> Vec<String> {
    let lacked = tree.english.glossary.lacked(&locale.glossary);
    lacked
        .map(|(term, meaning)| {
            let about = format!(
                "The glossary's word for \"{term}\": what video editors in this language call it.\n\
                 It is: {meaning}\nUse it in the messages below."
            );
            format!("{}{} = {BLANK}\n", comment(&about), glossary::id(term))
        })
        .collect()
}

/// One message to translate, under everything there is to know about it.
fn request(
    english: &Entry,
    old: Option<&Entry>,
    forms: &[Form],
    tree: &Tree,
    glossary: &Glossary,
) -> String {
    let mut about = english.note.join("\n");
    about.push_str("\n\nEnglish:\n");
    about.push_str(&indented(&english.message));
    if let Some(old) = old {
        about.push_str(if old.made_from().is_some() {
            "The English has changed. This was the translation of what it said:\n"
        } else {
            "This translation does not say which English it is of. If it is right, copy it:\n"
        });
        about.push_str(&indented(&old.message));
    }
    let mut variables = Vec::new();
    let mut counted = Vec::new();
    let mut words = String::new();
    for (_, pattern) in parts(&english.message) {
        let reading = Reading::of(pattern);
        for name in reading.variables() {
            let name = format!("${name}");
            if !variables.contains(&name) {
                variables.push(name);
            }
        }
        for select in reading.selects.iter().filter(|select| select.is_plural()) {
            let name = format!("${}", select.variable);
            if !counted.contains(&name) {
                counted.push(name);
            }
        }
        for path in &reading.paths {
            words.push_str(&path.text);
            words.push('\n');
        }
    }
    if !variables.is_empty() {
        about.push_str(&format!("Variables: {}\n", variables.join(", ")));
    }
    for name in counted {
        about.push_str(&format!("Plural forms of {name}: {}\n", listed(forms)));
    }
    let terms: Vec<String> = tree
        .english
        .glossary
        .terms
        .iter()
        .filter(|(term, _)| uses(&words, term))
        .map(|(term, meaning)| match glossary.word(term) {
            Some(word) => format!("    {term} = {word}\n"),
            None => format!(
                "    {term} has no word yet. It is: {meaning}. Give it one in {}\n",
                glossary::id(term)
            ),
        })
        .collect();
    if !terms.is_empty() {
        about.push_str(&format!("Glossary:\n{}", terms.concat()));
    }
    about.push_str(&mark(&fingerprint(&english.message)));
    format!(
        "{}{}",
        comment(&about),
        written(&blank(&english.message, forms))
    )
}

fn comment(text: &str) -> String {
    text.lines()
        .map(|line| match line.trim_end() {
            "" => "#\n".to_owned(),
            line => format!("# {line}\n"),
        })
        .collect()
}

fn indented(message: &Message) -> String {
    written(message)
        .lines()
        .map(|line| format!("    {line}\n"))
        .collect()
}

/// A message as it goes in a file.
pub(crate) fn written(message: &Message) -> String {
    serialize(&ast::Resource {
        body: vec![ast::Entry::Message(message.clone())],
    })
}

/// The English message with a blank for each text its translation needs.
fn blank(english: &Message, forms: &[Form]) -> Message {
    let empty = |pattern: &Pattern| shape(choices(pattern), &mut Vec::new(), forms);
    Message {
        id: english.id.clone(),
        value: english.value.as_ref().map(empty),
        attributes: english
            .attributes
            .iter()
            .map(|attribute| ast::Attribute {
                id: attribute.id.clone(),
                value: empty(&attribute.value),
            })
            .collect(),
        comment: None,
    }
}

/// One choice of the English: what it chooses on, and its cases.
type Choice<'p> = (&'p str, &'p [Variant<String>]);

/// The choices in a pattern that are not inside another.
fn choices(pattern: &Pattern) -> Vec<Choice<'_>> {
    fn within(expression: &Expression<String>) -> Option<Choice<'_>> {
        match expression {
            Expression::Select {
                selector: InlineExpression::VariableReference { id },
                variants,
            } => Some((&id.name, variants)),
            Expression::Inline(InlineExpression::Placeable { expression }) => within(expression),
            _ => None,
        }
    }
    pattern
        .elements
        .iter()
        .filter_map(|element| match element {
            PatternElement::Placeable { expression } => within(expression),
            PatternElement::TextElement { .. } => None,
        })
        .collect()
}

/// Blanks for `choices`, each inside the one before, so that every blank
/// takes a whole sentence.
fn shape<'p>(mut open: Vec<Choice<'p>>, chosen: &mut Vec<&'p str>, forms: &[Form]) -> Pattern {
    if open.is_empty() {
        return Pattern {
            elements: vec![PatternElement::TextElement {
                value: BLANK.to_owned(),
            }],
        };
    }
    let (variable, variants) = open.remove(0);
    let inside = |variant: &'p Variant<String>| {
        let mut all = choices(&variant.value);
        all.extend(&open);
        all
    };
    let Some(default) = variants.iter().find(|variant| variant.default) else {
        return shape(open, chosen, forms);
    };
    let plural = Select::of(variable, variants).is_plural();
    let numbered = |variant: &&Variant<String>| matches!(Key::of(&variant.key), Key::Number(_));
    let needless = plural && forms.len() < 2 && !variants.iter().any(|one| numbered(&one));
    if needless || chosen.contains(&variable) {
        return shape(inside(default), chosen, forms);
    }
    chosen.push(variable);
    let mut cases = Vec::new();
    for variant in variants
        .iter()
        .filter(|variant| !plural || numbered(variant))
    {
        cases.push(Variant {
            key: variant.key.clone(),
            value: shape(inside(variant), chosen, forms),
            default: variant.default,
        });
    }
    if plural {
        for form in forms {
            cases.push(Variant {
                key: VariantKey::Identifier {
                    name: form.name.to_owned(),
                },
                value: shape(inside(default), chosen, forms),
                default: form.name == "other",
            });
        }
    }
    chosen.pop();
    Pattern {
        elements: vec![PatternElement::Placeable {
            expression: Expression::Select {
                selector: InlineExpression::VariableReference {
                    id: ast::Identifier {
                        name: variable.to_owned(),
                    },
                },
                variants: cases,
            },
        }],
    }
}

/// Writes a sheet, unless it would replace one with work in it that has not
/// been applied.
pub(crate) fn write(tree: &Tree, locale: &Locale, sheet: &Sheet, to: &Path) -> Result<(), String> {
    keep_work(tree, locale, to)?;
    if let Some(folder) = to.parent() {
        fs::create_dir_all(folder).map_err(|error| format!("{}: {error}", folder.display()))?;
    }
    fs::write(to, &sheet.text).map_err(|error| format!("{}: {error}", to.display()))
}

/// Refuses when the sheet at `path` holds words that are not in the tree.
pub(crate) fn keep_work(tree: &Tree, locale: &Locale, path: &Path) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let old = Area::open(path)?;
    let filed: HashMap<&str, &Entry> = locale
        .entries()
        .map(|(_, entry)| (entry.id(), entry))
        .collect();
    let filed = |entry: &Entry| {
        if let Some(term) = tree.english.glossary.asked(entry.id()) {
            return entry.words().as_deref() == locale.glossary.word(term);
        }
        filed
            .get(entry.id())
            .is_some_and(|have| canonical(&have.message) == canonical(&entry.message))
    };
    let english: HashMap<&str, &Entry> = tree.wanted().map(|one| (one.id(), one)).collect();
    // Work on an English that has changed since cannot be used any more, and
    // a direction is filled in by the tool.
    let of_today = |entry: &Entry| {
        entry.made_from().is_none_or(|made_from| {
            english
                .get(entry.id())
                .is_some_and(|english| fingerprint(&english.message) == made_from)
        })
    };
    let work = old.entries.iter().any(|entry| {
        entry.id() != DIRECTION && !is_blank(&entry.message) && !filed(entry) && of_today(entry)
    });
    if work || !old.faults.is_empty() {
        return Err(format!(
            "{} holds translations that are not applied: apply it, or delete it",
            path.display()
        ));
    }
    Ok(())
}
