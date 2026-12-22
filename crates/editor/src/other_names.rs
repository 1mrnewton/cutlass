//! The other names people search the shelves by, such as negative for
//! Invert and whip for the Motion Blur transitions. They are all in
//! `other_names.txt`, which says how to add one.

use std::collections::HashMap;
use std::sync::OnceLock;

use cutlass_model::{Rank, Search, Words};

const NAMES: &str = include_str!("other_names.txt");

/// What a line's name starts with when it is a whole category's.
const CATEGORY: &str = "category ";

/// A shelf whose things have other names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shelved {
    Effect,
    Transition,
    Filter,
    Animation,
    Font,
}

impl Shelved {
    const ALL: [Self; 5] = [
        Self::Effect,
        Self::Transition,
        Self::Filter,
        Self::Animation,
        Self::Font,
    ];

    /// The word a line of `other_names.txt` and of the catalog starts with.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Effect => "effect",
            Self::Transition => "transition",
            Self::Filter => "filter",
            Self::Animation => "animation",
            Self::Font => "font",
        }
    }
}

/// The other names of each thing, by its shelf and its name.
type Named = HashMap<(Shelved, &'static str), Vec<Words>>;

/// Every line of `other_names.txt`.
struct Names {
    items: Named,
    /// The lines that name a whole category.
    categories: Named,
}

/// Each line of `text` that names something: its shelf, the name (with
/// `category ` before a category's) and the other names.
fn lines(text: &'static str) -> impl Iterator<Item = (Shelved, &'static str, &'static str)> {
    text.lines().filter_map(|line| {
        let (kind, rest) = line.trim().split_once(' ')?;
        let kind = Shelved::ALL.into_iter().find(|known| known.key() == kind)?;
        let (name, others) = rest.split_once(": ")?;
        Some((kind, name.trim(), others))
    })
}

fn names() -> &'static Names {
    static NAMED: OnceLock<Names> = OnceLock::new();
    NAMED.get_or_init(|| {
        let mut names = Names {
            items: Named::new(),
            categories: Named::new(),
        };
        for (kind, name, others) in lines(NAMES) {
            let (named, name) = match name.strip_prefix(CATEGORY) {
                Some(category) => (&mut names.categories, category),
                None => (&mut names.items, name),
            };
            named
                .entry((kind, name))
                .or_default()
                .extend(others.split(',').map(Words::new));
        }
        names
    })
}

fn of<'n>(named: &'n Named, shelf: Shelved, name: &'n str) -> Vec<&'n Words> {
    named
        .get(&(shelf, name))
        .map_or_else(Vec::new, |others| others.iter().collect())
}

/// How close the thing called `name` on `shelf` is to `search`, by its
/// name, its other names, then its category with that one's other names
/// and the `also` words it goes by; `None` when a typed word is in none of
/// them.
#[must_use]
pub fn shelf_rank(
    search: &Search,
    shelf: Shelved,
    name: &str,
    category: &str,
    also: &[&str],
) -> Option<Rank> {
    if search.is_blank() {
        return Some(Rank::default());
    }
    let also: Vec<Words> = std::iter::once(&category)
        .chain(also)
        .map(|words| Words::new(words))
        .collect();
    let mut groups = of(&names().categories, shelf, category);
    groups.extend(&also);
    search.rank(name, &of(&names().items, shelf, name), &groups)
}

/// How close the font face labelled `label`, such as "Poppins SemiBold",
/// is to `search`, by its label and its family's other names.
#[must_use]
pub fn font_rank(search: &Search, label: &str) -> Option<Rank> {
    if search.is_blank() {
        return Some(Rank::default());
    }
    // The longest family the label starts with is the one it is of.
    let family = names()
        .items
        .keys()
        .filter(|(shelf, family)| {
            *shelf == Shelved::Font
                && label
                    .strip_prefix(family)
                    .is_some_and(|style| style.is_empty() || style.starts_with(' '))
        })
        .max_by_key(|(_, family)| family.len());
    let others = family.map_or_else(Vec::new, |(_, family)| {
        of(&names().items, Shelved::Font, family)
    });
    search.rank(label, &others, &[])
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use cutlass_model::ANIMATION_PRESETS;

    use super::*;

    /// The names and the categories each shelf has.
    fn on_shelf(shelf: Shelved) -> (HashSet<String>, HashSet<String>) {
        let own = |(name, category): (&str, &str)| (name.to_owned(), category.to_owned());
        match shelf {
            Shelved::Effect => crate::effect_cards()
                .iter()
                .map(|card| own((&card.name, &card.category)))
                .unzip(),
            Shelved::Transition => crate::transition_offers()
                .iter()
                .map(|offer| own((offer.name, offer.category)))
                .unzip(),
            Shelved::Filter => cutlass_effects::looks()
                .iter()
                .map(|look| own((&look.name, &look.category)))
                .unzip(),
            Shelved::Animation => ANIMATION_PRESETS
                .iter()
                .map(|preset| own((preset.name, "")))
                .unzip(),
            Shelved::Font => cutlass_fonts::FAMILIES
                .iter()
                .chain(cutlass_fonts::SYMBOLS)
                .map(|family| own((family.name, "")))
                .unzip(),
        }
    }

    #[test]
    fn every_line_names_something_on_its_shelf_once() {
        let mut seen = HashSet::new();
        let mut wrong = Vec::new();
        for (shelf, name, others) in lines(NAMES) {
            let (names, categories) = on_shelf(shelf);
            let known = match name.strip_prefix(CATEGORY) {
                Some(category) => categories.contains(category),
                None => names.contains(name),
            };
            if !known {
                wrong.push(format!("no {} is called {name}", shelf.key()));
            }
            if !seen.insert((shelf, name)) {
                wrong.push(format!("{} {name} has two lines", shelf.key()));
            }
            // "filter glow" asks for a filter, so nothing else goes by one.
            if others
                .split(|letter: char| !letter.is_alphanumeric())
                .any(|word| Shelved::ALL.iter().any(|kind| kind.key() == word))
            {
                wrong.push(format!("{} {name} goes by a kind", shelf.key()));
            }
            if others.split(',').any(|other| other.trim().is_empty()) {
                wrong.push(format!("{} {name} has an empty name", shelf.key()));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn every_line_is_read() {
        let written = NAMES
            .lines()
            .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
            .count();
        assert_eq!(lines(NAMES).count(), written);
    }

    #[test]
    fn a_face_goes_by_its_familys_other_names() {
        let finds = |typed: &str, label: &str| font_rank(&Search::new(typed), label).is_some();
        assert!(finds("wide", "Montserrat Black"));
        assert!(finds("geometric semibold", "Poppins SemiBold"));
        assert!(finds("mono", "JetBrains Mono"));
        // Not every face that starts with the same letters.
        assert!(!finds("neutral", "Interstate"));
        assert!(!finds("wide", "Unknown Face"));
    }
}
