//! How words typed into a search find a named thing: an effect, a font,
//! a sticker. Every shelf and the agent's catalog search through here, so
//! a word finds the same things everywhere.
//!
//! A typed word matches where a word starts, never inside one: "dial" does
//! not find "Radial Blur". It may run over a gap ("lightleak" finds "Light
//! Leak"), and a plural finds the word it is made of.

/// A text cut into words, ready to be searched: its letters and digits in
/// lower case, with the places a word starts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Words {
    letters: Vec<char>,
    /// Where each word starts in `letters`, in order, no two the same.
    starts: Vec<usize>,
}

impl Words {
    /// The words of `text`. A space or a mark ends one, and so do a capital
    /// after a small letter and a change between letters and digits, so
    /// "JetBrainsMono" is three words and "8mm" two. An apostrophe does not.
    #[must_use]
    pub fn new(text: &str) -> Self {
        let mut words = Self::default();
        let mut last: Option<char> = None;
        for letter in text.chars() {
            if matches!(letter, '\'' | '\u{2019}') {
                continue;
            }
            if !letter.is_alphanumeric() {
                last = None;
                continue;
            }
            let starts = last.is_none_or(|last| {
                (last.is_lowercase() && letter.is_uppercase())
                    || last.is_numeric() != letter.is_numeric()
            });
            if starts {
                words.starts.push(words.letters.len());
            }
            words.letters.extend(letter.to_lowercase());
            last = Some(letter);
        }
        words
    }

    /// How well `asked` matches here, and which of these words it covers.
    fn find(&self, asked: &[char]) -> Option<(Fit, std::ops::Range<usize>)> {
        let mut part = None;
        for (index, &start) in self.starts.iter().enumerate() {
            if !self.letters[start..].starts_with(asked) {
                continue;
            }
            let end = start + asked.len();
            let after = self.starts.partition_point(|&start| start < end);
            if end == self.letters.len() || self.starts.get(after) == Some(&end) {
                return Some((Fit::Whole, index..after));
            }
            part.get_or_insert((Fit::Start, index..after));
        }
        if part.is_none() && asked.iter().any(|&letter| unspaced(letter)) {
            part = self
                .letters
                .windows(asked.len())
                .any(|letters| letters == asked)
                .then_some((Fit::Start, 0..0));
        }
        part
    }
}

/// A letter of a script written without spaces between words (Thai to
/// Myanmar, Khmer, and the Chinese, Japanese and Korean blocks), where a
/// word's start cannot be told, so a match may begin anywhere.
fn unspaced(letter: char) -> bool {
    matches!(letter,
        '\u{0E00}'..='\u{0EFF}'
        | '\u{1000}'..='\u{109F}'
        | '\u{1780}'..='\u{17FF}'
        | '\u{2E80}'..='\u{D7FF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{FF00}'..='\u{FFEF}'
        | '\u{20000}'..='\u{3FFFF}')
}

/// A typed word is a whole word of a text, or only starts one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    Whole,
    Start,
}

/// How close a thing is to what was typed; a lower one is closer. A hit in
/// its name comes before one in its other names, and that before one in
/// its groups; a whole word before the start of one; then the name with
/// the fewest words nobody typed, so "blur" gives Blur before Lens Blur.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rank {
    cost: u32,
    untyped: usize,
}

/// What was typed into a search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Search {
    words: Vec<Vec<char>>,
    /// Nothing at all was typed, which finds everything.
    blank: bool,
}

impl Search {
    #[must_use]
    pub fn new(typed: &str) -> Self {
        Self {
            words: typed
                .split_whitespace()
                .map(|word| Words::new(word).letters)
                .filter(|word| !word.is_empty())
                .collect(),
            blank: typed.trim().is_empty(),
        }
    }

    /// Nothing was typed, so everything is found.
    #[must_use]
    pub fn is_blank(&self) -> bool {
        self.blank
    }

    /// How close a thing is, or `None` when a typed word is nowhere in it.
    /// `name` is what it is called, `others` its other names, and `groups`
    /// what it is filed under, such as its category.
    #[must_use]
    pub fn rank(&self, name: &str, others: &[&Words], groups: &[&Words]) -> Option<Rank> {
        if self.blank {
            return Some(Rank::default());
        }
        if self.words.is_empty() {
            return None;
        }
        let name = Words::new(name);
        let mut typed = vec![false; name.starts.len()];
        let mut cost = 0;
        for word in &self.words {
            cost += word_cost(word, &name, others, groups, &mut typed).or_else(|| {
                // "leaks" is asked of a Leak, "flashes" of a Flash.
                ["s", "es"].iter().find_map(|ending| {
                    let ending: Vec<char> = ending.chars().collect();
                    let one = word.strip_suffix(ending.as_slice())?;
                    (one.len() >= 3)
                            .then(|| word_cost(one, &name, others, groups, &mut typed))?
                            // Only a whole word is the one the plural is of.
                            .filter(|cost| cost % 2 == 0)
                })
            })?;
        }
        let untyped = if typed.contains(&true) {
            typed.iter().filter(|typed| !**typed).count()
        } else {
            // Found by its other names or groups: its own say nothing of
            // how close it is, so such things stay in shelf order.
            usize::MAX
        };
        Some(Rank { cost, untyped })
    }

    /// Those of `items` that `rank` ranks, the closest first; equally close
    /// ones, and all of them when nothing was typed, stay in their order.
    pub fn pick<T>(
        &self,
        items: impl IntoIterator<Item = T>,
        rank: impl Fn(&Self, &T) -> Option<Rank>,
    ) -> Vec<T> {
        let mut found: Vec<(Rank, T)> = items
            .into_iter()
            .filter_map(|item| Some((rank(self, &item)?, item)))
            .collect();
        found.sort_by_key(|(rank, _)| *rank);
        found.into_iter().map(|(_, item)| item).collect()
    }
}

/// What one typed word costs in the closest place it is found: even for a
/// whole word, one more for the start of one.
fn word_cost(
    word: &[char],
    name: &Words,
    others: &[&Words],
    groups: &[&Words],
    typed: &mut [bool],
) -> Option<u32> {
    let cost = |place: u32, fit: Fit| place + u32::from(fit == Fit::Start);
    if let Some((fit, covered)) = name.find(word) {
        typed[covered].fill(true);
        return Some(cost(0, fit));
    }
    let best = |texts: &[&Words], place| {
        texts
            .iter()
            .filter_map(|text| text.find(word))
            .map(|(fit, _)| cost(place, fit))
            .min()
    };
    best(others, 2).or_else(|| best(groups, 4))
}

#[cfg(test)]
mod tests {
    use super::{Search, Words};

    /// The names `typed` finds, each given with its other names and group.
    fn found<'a>(typed: &str, items: &[(&'a str, &str, &str)]) -> Vec<&'a str> {
        Search::new(typed)
            .pick(items.iter(), |search, (name, others, group)| {
                let others: Vec<Words> = others.split(',').map(Words::new).collect();
                let others: Vec<&Words> = others.iter().collect();
                search.rank(name, &others, &[&Words::new(group)])
            })
            .into_iter()
            .map(|(name, ..)| *name)
            .collect()
    }

    const SHELF: &[(&str, &str, &str)] = &[
        ("Lens Blur", "bokeh", "Blur"),
        ("Radial Blur", "spin", "Blur"),
        ("Blur", "gaussian, soften", "Blur"),
        ("Invert", "negative, inverse", "Basic"),
        ("Colour Negative", "", "Film"),
        ("Super 8", "8mm, home movie", "Retro"),
        ("Light Leak", "", "Light"),
        ("Speed Lines", "zoom", "Blur"),
    ];

    #[test]
    fn a_word_matches_where_a_word_starts_and_not_inside_one() {
        assert!(found("dial", SHELF).is_empty());
        assert_eq!(found("rad", SHELF), ["Radial Blur"]);
        assert_eq!(found("RADIAL", SHELF), ["Radial Blur"]);
        assert!(found("radial leak", SHELF).is_empty());
    }

    #[test]
    fn the_exact_name_comes_first_then_names_then_other_names_then_groups() {
        assert_eq!(
            found("blur", SHELF),
            ["Blur", "Lens Blur", "Radial Blur", "Speed Lines"]
        );
        assert_eq!(found("negative", SHELF), ["Colour Negative", "Invert"]);
        assert_eq!(found("neg", SHELF), ["Colour Negative", "Invert"]);
    }

    #[test]
    fn gaps_plurals_and_numbers_do_not_matter() {
        assert_eq!(found("lightleak", SHELF), ["Light Leak"]);
        assert_eq!(found("light-leak", SHELF), ["Light Leak"]);
        assert_eq!(found("light leaks", SHELF), ["Light Leak"]);
        assert_eq!(found("super8", SHELF), ["Super 8"]);
        assert_eq!(found("8mm", SHELF), ["Super 8"]);
        assert_eq!(found("8 mm", SHELF), ["Super 8"]);
        assert_eq!(found("home movies", SHELF), ["Super 8"]);
        // "lens" is a word of its own, not the plural of a start.
        assert_eq!(found("lens", SHELF), ["Lens Blur"]);
    }

    #[test]
    fn nothing_typed_is_everything_and_only_marks_are_nothing() {
        let all: Vec<&str> = SHELF.iter().map(|(name, ..)| *name).collect();
        assert_eq!(found("", SHELF), all);
        assert_eq!(found("  \t", SHELF), all);
        assert!(found("&", SHELF).is_empty());
        assert_eq!(found("light & leak", SHELF), ["Light Leak"]);
    }

    #[test]
    fn capitals_split_a_name_and_an_apostrophe_does_not() {
        let faces = [("JetBrainsMono", "", ""), ("Summer '76", "", "")];
        assert_eq!(found("mono", &faces), ["JetBrainsMono"]);
        assert_eq!(found("76", &faces), ["Summer '76"]);
        assert_eq!(found("don't", &[("Dont", "", "")]), ["Dont"]);
    }

    #[test]
    fn a_script_with_no_spaces_matches_anywhere() {
        let faces = [("ヒラギノ角ゴシック", "", ""), ("Noto Sans", "", "")];
        assert_eq!(found("ゴシック", &faces), ["ヒラギノ角ゴシック"]);
        assert!(found("明朝", &faces).is_empty());
    }
}
