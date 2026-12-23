//! What one piece of Fluent text can say: every combination of its choices,
//! and the variables and words in each.

use std::collections::BTreeSet;
use std::fmt;

use fluent_syntax::ast::{self, Expression, InlineExpression, PatternElement, VariantKey};
use fluent_syntax::unicode::unescape_unicode_to_string;

pub(crate) type Pattern = ast::Pattern<String>;
pub(crate) type Message = ast::Message<String>;

/// What a sheet has where a translation goes.
pub(crate) const BLANK: &str = "____";

/// More combinations than this in one message is a mistake.
const MAX_PATHS: usize = 1_000;

/// The plural forms there are, in the order they are written.
pub(crate) const FORMS: [&str; 6] = ["zero", "one", "two", "few", "many", "other"];

/// The name of a variant.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Key {
    Word(String),
    Number(String),
}

impl Key {
    pub(crate) fn of(key: &VariantKey<String>) -> Self {
        match key {
            VariantKey::Identifier { name } => Self::Word(name.clone()),
            VariantKey::NumberLiteral { value } => Self::Number(value.clone()),
        }
    }

    pub(crate) fn is(&self, word: &str) -> bool {
        matches!(self, Self::Word(name) if name == word)
    }
}

impl fmt::Display for Key {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Word(name) | Self::Number(name)) = self;
        write!(out, "[{name}]")
    }
}

/// One `{ $variable -> ... }`.
#[derive(Debug)]
pub(crate) struct Select {
    pub(crate) variable: String,
    pub(crate) keys: Vec<Key>,
    pub(crate) default: Option<Key>,
}

impl Select {
    pub(crate) fn of(variable: &str, variants: &[ast::Variant<String>]) -> Self {
        Self {
            variable: variable.to_owned(),
            keys: variants.iter().map(|one| Key::of(&one.key)).collect(),
            default: variants
                .iter()
                .find(|one| one.default)
                .map(|one| Key::of(&one.key)),
        }
    }

    /// Whether it counts, rather than choosing between named cases.
    pub(crate) fn is_plural(&self) -> bool {
        self.default.as_ref().is_some_and(|key| key.is("other"))
            && self.keys.iter().all(|key| match key {
                Key::Number(_) => true,
                Key::Word(name) => FORMS.contains(&name.as_str()),
            })
    }
}

/// The text for one combination of choices.
#[derive(Clone, Debug, Default)]
pub(crate) struct Path {
    pub(crate) choices: Vec<(String, Key)>,
    /// The words, with each variable as `{$name}`.
    pub(crate) text: String,
    pub(crate) shown: BTreeSet<String>,
}

impl Path {
    pub(crate) fn chosen(&self, variable: &str) -> Option<&Key> {
        let mut choices = self.choices.iter();
        choices
            .find(|(name, _)| name == variable)
            .map(|(_, key)| key)
    }

    /// ` in [few]`, to say where a fault is.
    pub(crate) fn place(&self) -> String {
        if self.choices.is_empty() {
            return String::new();
        }
        let keys: Vec<String> = self
            .choices
            .iter()
            .map(|(_, key)| key.to_string())
            .collect();
        format!(" in {}", keys.join(" "))
    }
}

/// A pattern, read.
#[derive(Debug, Default)]
pub(crate) struct Reading {
    pub(crate) selects: Vec<Select>,
    pub(crate) paths: Vec<Path>,
    /// What it uses that the app's messages may not.
    pub(crate) wrong: Vec<String>,
}

impl Reading {
    pub(crate) fn of(pattern: &Pattern) -> Self {
        let mut reading = Self::default();
        reading.paths = reading.expand(pattern, Path::default());
        reading
    }

    /// Every variable, shown or chosen on.
    pub(crate) fn variables(&self) -> BTreeSet<&str> {
        let shown = self.paths.iter().flat_map(|path| &path.shown);
        shown
            .chain(self.selects.iter().map(|select| &select.variable))
            .map(String::as_str)
            .collect()
    }

    /// Whether nothing was filled in.
    pub(crate) fn is_blank(&self) -> bool {
        self.wrong.is_empty() && self.paths.iter().all(|path| path.text.trim() == BLANK)
    }

    fn fault(&mut self, what: String) {
        if !self.wrong.contains(&what) {
            self.wrong.push(what);
        }
    }

    fn expand(&mut self, pattern: &Pattern, start: Path) -> Vec<Path> {
        let mut paths = vec![start];
        for element in &pattern.elements {
            match element {
                PatternElement::TextElement { value } => {
                    for path in &mut paths {
                        path.text.push_str(value);
                    }
                }
                PatternElement::Placeable { expression } => {
                    paths = self.place(expression, paths);
                }
            }
        }
        paths
    }

    fn place(&mut self, expression: &Expression<String>, mut paths: Vec<Path>) -> Vec<Path> {
        match expression {
            Expression::Select { selector, variants } => {
                let InlineExpression::VariableReference { id } = selector else {
                    self.fault("only a $variable may be chosen on".to_owned());
                    return paths;
                };
                let select = Select::of(&id.name, variants);
                let mut all = Vec::new();
                for path in paths {
                    // Chosen on before: the same case applies here.
                    let settled = path
                        .chosen(&id.name)
                        .filter(|key| select.keys.contains(key))
                        .cloned();
                    for variant in variants {
                        let key = Key::of(&variant.key);
                        if settled.as_ref().is_some_and(|settled| *settled != key) {
                            continue;
                        }
                        let mut path = path.clone();
                        if path.chosen(&id.name).is_none() {
                            path.choices.push((id.name.clone(), key));
                        }
                        all.extend(self.expand(&variant.value, path));
                        if all.len() > MAX_PATHS {
                            self.fault(format!("it has more than {MAX_PATHS} combinations"));
                            return all;
                        }
                    }
                }
                self.selects.push(select);
                all
            }
            Expression::Inline(inline) => {
                match inline {
                    InlineExpression::StringLiteral { value } => {
                        let words = unescape_unicode_to_string(value);
                        for path in &mut paths {
                            path.text.push_str(&words);
                        }
                    }
                    InlineExpression::NumberLiteral { value } => {
                        for path in &mut paths {
                            path.text.push_str(value);
                        }
                    }
                    InlineExpression::VariableReference { id } => {
                        for path in &mut paths {
                            path.text.push_str(&format!("{{${}}}", id.name));
                            path.shown.insert(id.name.clone());
                        }
                    }
                    InlineExpression::Placeable { expression } => {
                        return self.place(expression, paths);
                    }
                    InlineExpression::FunctionReference { id, .. } => {
                        self.fault(format!("the app has no function {}()", id.name));
                    }
                    InlineExpression::MessageReference { id, .. } => self.fault(format!(
                        "{{ {} }} is another message, which may be missing: write the words out",
                        id.name
                    )),
                    InlineExpression::TermReference { id, .. } => self.fault(format!(
                        "{{ -{} }} is a term, which may be missing: write the words out",
                        id.name
                    )),
                }
                paths
            }
        }
    }
}

/// The message's own parts: its value, then its attributes by name.
pub(crate) fn parts(message: &Message) -> impl Iterator<Item = (Option<&str>, &Pattern)> {
    let value = message.value.iter().map(|value| (None, value));
    value.chain(
        message
            .attributes
            .iter()
            .map(|attribute| (Some(attribute.id.name.as_str()), &attribute.value)),
    )
}

/// Whether a sheet's entry came back as it went out.
pub(crate) fn is_blank(message: &Message) -> bool {
    parts(message).all(|(_, pattern)| Reading::of(pattern).is_blank())
}

/// The value and attributes, written so that two messages which say the same
/// give the same text however their files are laid out. It is our own form,
/// not the Fluent crate's: fingerprints are kept in files and must not change
/// with an update of it.
pub(crate) fn canonical(message: &Message) -> String {
    let mut out = String::new();
    for (name, pattern) in parts(message) {
        out.push('\u{1}');
        out.push_str(name.unwrap_or_default());
        out.push('\u{2}');
        write_pattern(&mut out, pattern);
    }
    out
}

/// The hash a translation carries of the English it was made from: 32-bit
/// FNV-1a of [`canonical`].
pub(crate) fn fingerprint(message: &Message) -> String {
    let mut hash = 0x811c_9dc5_u32;
    for byte in canonical(message).bytes() {
        hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
    }
    format!("{hash:08x}")
}

fn write_pattern(out: &mut String, pattern: &Pattern) {
    for element in &pattern.elements {
        match element {
            PatternElement::TextElement { value } => out.push_str(value),
            PatternElement::Placeable { expression } => write_expression(out, expression),
        }
    }
}

fn write_expression(out: &mut String, expression: &Expression<String>) {
    out.push('\u{3}');
    match expression {
        Expression::Inline(inline) => write_inline(out, inline),
        Expression::Select { selector, variants } => {
            write_inline(out, selector);
            for variant in variants {
                out.push(if variant.default { '\u{5}' } else { '\u{6}' });
                out.push_str(&Key::of(&variant.key).to_string());
                write_pattern(out, &variant.value);
            }
        }
    }
    out.push('\u{4}');
}

fn write_inline(out: &mut String, inline: &InlineExpression<String>) {
    let mut named = |sign: &str, id: &str, attribute: Option<&ast::Identifier<String>>| {
        out.push_str(sign);
        out.push_str(id);
        if let Some(attribute) = attribute {
            out.push('.');
            out.push_str(&attribute.name);
        }
    };
    match inline {
        InlineExpression::StringLiteral { value } => named("\"", value, None),
        InlineExpression::NumberLiteral { value } => named("#", value, None),
        InlineExpression::VariableReference { id } => named("$", &id.name, None),
        // `check` refuses the next three, so their arguments do not matter.
        InlineExpression::FunctionReference { id, .. } => named("()", &id.name, None),
        InlineExpression::MessageReference { id, attribute } => {
            named("", &id.name, attribute.as_ref());
        }
        InlineExpression::TermReference { id, attribute, .. } => {
            named("-", &id.name, attribute.as_ref());
        }
        InlineExpression::Placeable { expression } => write_expression(out, expression),
    }
}
