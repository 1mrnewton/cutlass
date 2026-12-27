//! The plural forms a language needs, and numbers that take each.

use intl_pluralrules::{PluralCategory, PluralRuleType, PluralRules};
use unic_langid::LanguageIdentifier;

use crate::pattern::FORMS;

/// Whole numbers tried for each form. The rules repeat after a hundred.
const TRIED: usize = 200;

/// One plural form of a language.
#[derive(Debug)]
pub(crate) struct Form {
    pub(crate) name: &'static str,
    /// A few numbers that take it.
    pub(crate) examples: Vec<String>,
    /// Whether one number alone takes it, so that the words can name it:
    /// "one clip" needs no digit, but Russian `one` is also 21.
    pub(crate) single: bool,
}

/// The forms `tag` needs. A language the rules do not know counts like
/// English, as it does in the app.
pub(crate) fn forms(tag: &LanguageIdentifier) -> Vec<Form> {
    let bare = LanguageIdentifier::from_parts(tag.language, None, None, &[]);
    let known = [tag.clone(), bare]
        .into_iter()
        .find_map(|tag| PluralRules::create(tag, PluralRuleType::CARDINAL).ok());
    let Some(rules) = known.or_else(|| {
        let english: LanguageIdentifier = "en".parse().ok()?;
        PluralRules::create(english, PluralRuleType::CARDINAL).ok()
    }) else {
        return Vec::new();
    };
    let mut forms: Vec<Form> = Vec::new();
    let mut note = |category: PluralCategory, number: &str, whole: bool| {
        let name = name(&category);
        match forms.iter_mut().find(|form| form.name == name) {
            Some(form) => {
                form.single = false;
                // Fractions only stand for a form that no whole number takes.
                if whole && form.examples.len() < 3 {
                    form.examples.push(number.to_owned());
                }
            }
            None => forms.push(Form {
                name,
                examples: vec![number.to_owned()],
                single: whole,
            }),
        }
    };
    for number in (0..=TRIED).chain([1_000, 1_000_000]) {
        if let Ok(category) = rules.select(number) {
            note(category, &number.to_string(), true);
        }
    }
    for number in ["0.5", "1.5", "2.5"] {
        if let Ok(category) = rules.select(number) {
            note(category, number, false);
        }
    }
    forms.sort_by_key(|form| FORMS.iter().position(|name| *name == form.name));
    forms
}

fn name(category: &PluralCategory) -> &'static str {
    match category {
        PluralCategory::ZERO => "zero",
        PluralCategory::ONE => "one",
        PluralCategory::TWO => "two",
        PluralCategory::FEW => "few",
        PluralCategory::MANY => "many",
        PluralCategory::OTHER => "other",
    }
}

/// `one (1), other (0, 2, 3)`.
pub(crate) fn listed<'f>(forms: impl IntoIterator<Item = &'f Form>) -> String {
    let all: Vec<String> = forms
        .into_iter()
        .map(|form| format!("{} ({})", form.name, form.examples.join(", ")))
        .collect();
    all.join(", ")
}
