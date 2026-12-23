//! The stretched, accented English as files, to look at. A debug build of the
//! app makes the same words in memory under `CUTLASS_LANGUAGE=en-XA`.

use cutlass_i18n::support::{accent, bracket};
use fluent_syntax::ast::{Expression, InlineExpression, PatternElement};

use crate::pattern::{Message, Pattern};
use crate::sheet::written;
use crate::tree::{FACTS, SAMPLE, Tree};

/// Each area's file name and text.
pub(crate) fn pseudo(tree: &Tree) -> Vec<(String, String)> {
    tree.english
        .areas
        .iter()
        .filter(|area| area.name != FACTS && area.name != SAMPLE)
        .map(|area| {
            let messages: Vec<String> = area
                .entries
                .iter()
                .map(|entry| written(&stretch(&entry.message)))
                .collect();
            (format!("{}.ftl", area.name), messages.join("\n"))
        })
        .collect()
}

fn stretch(message: &Message) -> Message {
    let mut message = message.clone();
    if let Some(value) = &mut message.value {
        enclose(value);
    }
    for attribute in &mut message.attributes {
        enclose(&mut attribute.value);
    }
    message
}

/// Accents a whole pattern and puts it in brackets.
fn enclose(pattern: &mut Pattern) {
    accent_all(pattern);
    // A bracket at the start of a line would begin a case, so it is quoted.
    let brackets = bracket("");
    let (open, close) = brackets.split_at(1);
    let quoted = |value: &str| PatternElement::Placeable {
        expression: Expression::Inline(InlineExpression::StringLiteral {
            value: value.to_owned(),
        }),
    };
    pattern.elements.insert(0, quoted(open));
    pattern.elements.push(quoted(close));
}

fn accent_all(pattern: &mut Pattern) {
    for element in &mut pattern.elements {
        match element {
            PatternElement::TextElement { value } => *value = accent(value).into_owned(),
            PatternElement::Placeable { expression } => accent_within(expression),
        }
    }
}

fn accent_within(expression: &mut Expression<String>) {
    match expression {
        Expression::Select { variants, .. } => {
            for variant in variants {
                accent_all(&mut variant.value);
            }
        }
        Expression::Inline(InlineExpression::Placeable { expression }) => {
            accent_within(expression);
        }
        Expression::Inline(_) => {}
    }
}
