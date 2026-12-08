//! Numbers as English words: cardinals, ordinals, years, decimals, money
//! and clock times. American English leaves out the "and" after hundred;
//! British English says it.

use super::Accent;

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
/// Each power of a thousand, up to the largest a `u64` holds.
const SCALES: [&str; 7] = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
];

/// Below a hundred, with a space where the written form has a hyphen.
fn below_hundred(n: u64, out: &mut Vec<&'static str>) {
    let n = n as usize % 100;
    if n < 20 {
        out.push(ONES[n]);
    } else {
        out.push(TENS[n / 10]);
        if !n.is_multiple_of(10) {
            out.push(ONES[n % 10]);
        }
    }
}

/// Below a thousand, `and` after the hundred when `british`.
fn below_thousand(n: u64, british: bool, out: &mut Vec<&'static str>) {
    let (hundreds, rest) = (n / 100, n % 100);
    if hundreds > 0 {
        out.push(ONES[hundreds as usize]);
        out.push("hundred");
        if rest > 0 && british {
            out.push("and");
        }
    }
    if rest > 0 || hundreds == 0 {
        below_hundred(rest, out);
    }
}

/// `n` in words: "one hundred twenty three" (American) or "one hundred and
/// twenty three" (British).
#[must_use]
pub fn cardinal(n: u64, accent: Accent) -> String {
    let british = accent == Accent::British;
    if n == 0 {
        return "zero".to_owned();
    }
    let mut groups = Vec::new();
    let mut rest = n;
    while rest > 0 {
        groups.push(rest % 1000);
        rest /= 1000;
    }
    let mut out = Vec::new();
    for (scale, group) in groups.iter().enumerate().rev() {
        if *group == 0 {
            continue;
        }
        // British says "two thousand and five": an "and" before a last
        // group below a hundred.
        if british && scale == 0 && *group < 100 && !out.is_empty() {
            out.push("and");
        }
        below_thousand(*group, british, &mut out);
        if let Some(name) = SCALES.get(scale).filter(|name| !name.is_empty()) {
            out.push(name);
        }
    }
    out.join(" ")
}

/// The ordinal of a last word: "one" becomes "first", "twenty" "twentieth".
fn ordinal_word(word: &str) -> String {
    match word {
        "one" => "first".to_owned(),
        "two" => "second".to_owned(),
        "three" => "third".to_owned(),
        "five" => "fifth".to_owned(),
        "eight" => "eighth".to_owned(),
        "nine" => "ninth".to_owned(),
        "twelve" => "twelfth".to_owned(),
        _ if word.ends_with('y') => format!("{}ieth", &word[..word.len() - 1]),
        _ => format!("{word}th"),
    }
}

/// `n` as an ordinal: "twenty first".
#[must_use]
pub fn ordinal(n: u64, accent: Accent) -> String {
    let words = cardinal(n, accent);
    match words.rsplit_once(' ') {
        Some((head, last)) => format!("{head} {}", ordinal_word(last)),
        None => ordinal_word(&words),
    }
}

/// A four-digit year as it is said: "nineteen ninety nine", "two thousand
/// five", "twenty twenty four", "nineteen hundred", "eleven oh five".
#[must_use]
pub fn year(n: u64, accent: Accent) -> String {
    if !(1000..10_000).contains(&n) {
        return cardinal(n, accent);
    }
    let (high, low) = (n / 100, n % 100);
    if (2000..2010).contains(&n) || n.is_multiple_of(1000) {
        return cardinal(n, accent);
    }
    let mut out = Vec::new();
    below_hundred(high, &mut out);
    match low {
        0 => out.push("hundred"),
        1..=9 => {
            out.push("oh");
            below_hundred(low, &mut out);
        }
        _ => below_hundred(low, &mut out),
    }
    out.join(" ")
}

/// The plural of a year or a decade's words: "nineteen nineties".
#[must_use]
pub fn plural(words: &str) -> String {
    match words.rsplit_once(' ') {
        Some((head, last)) => format!("{head} {}", plural_word(last)),
        None => plural_word(words),
    }
}

fn plural_word(word: &str) -> String {
    if let Some(stem) = word.strip_suffix('y') {
        format!("{stem}ies")
    } else if word.ends_with('x') || word.ends_with('s') {
        format!("{word}es")
    } else {
        format!("{word}s")
    }
}

/// Each digit on its own: "oh" for zero is left to the caller.
#[must_use]
pub fn digits(text: &str) -> String {
    text.chars()
        .filter_map(|c| c.to_digit(10))
        .map(|d| ONES[d as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

/// A number as written, with commas between thousands and an optional
/// fraction: "1,234.5" is "one thousand two hundred thirty four point
/// five". `None` when it is not one.
#[must_use]
pub fn written(text: &str, accent: Accent) -> Option<String> {
    let (negative, text) = match text.strip_prefix(['-', '−']) {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (text, None),
    };
    if !commas_fit(whole) || fraction.is_some_and(|f| f.is_empty() || !all_digits(f)) {
        return None;
    }
    let plain: String = whole.chars().filter(|c| *c != ',').collect();
    let mut out = String::new();
    if negative {
        out.push_str("minus ");
    }
    if plain.is_empty() {
        out.push_str("zero");
    } else if plain.len() > 1 && plain.starts_with('0') {
        // A code or a phone number: digit by digit.
        out.push_str(&digits(&plain));
    } else {
        out.push_str(&cardinal(plain.parse().ok()?, accent));
    }
    if let Some(fraction) = fraction {
        out.push_str(" point ");
        out.push_str(&digits(fraction));
    }
    Some(out)
}

fn all_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// Digits, with commas only between groups of three, and at most 18 of
/// them so the value fits.
fn commas_fit(text: &str) -> bool {
    if text.is_empty() {
        return true;
    }
    let digits = text.bytes().filter(u8::is_ascii_digit).count();
    if digits > 18 || digits == 0 {
        return false;
    }
    if !text.contains(',') {
        return all_digits(text);
    }
    let mut groups = text.split(',');
    let first = groups.next().unwrap_or_default();
    (1..=3).contains(&first.len())
        && all_digits(first)
        && groups.all(|group| group.len() == 3 && all_digits(group))
}

/// An amount of money: `whole` units and `cents` hundredths, in the
/// currency `symbol` ($, £ or €). "three dollars and fifty cents".
#[must_use]
pub fn money(whole: u64, cents: Option<u64>, symbol: char, accent: Accent) -> String {
    let (one, many, small_one, small_many) = match symbol {
        '£' => ("pound", "pounds", "penny", "pence"),
        '€' => ("euro", "euros", "cent", "cents"),
        _ => ("dollar", "dollars", "cent", "cents"),
    };
    let mut out = format!(
        "{} {}",
        cardinal(whole, accent),
        if whole == 1 { one } else { many }
    );
    if let Some(cents) = cents.filter(|cents| *cents > 0) {
        out.push_str(" and ");
        out.push_str(&cardinal(cents, accent));
        out.push(' ');
        out.push_str(if cents == 1 { small_one } else { small_many });
    }
    out
}

/// A clock time: "three thirty", "three oh five", "three o'clock".
#[must_use]
pub fn clock(hours: u64, minutes: u64, accent: Accent, with_suffix: bool) -> String {
    let hour = cardinal(hours, accent);
    match minutes {
        0 if with_suffix => hour,
        0 => format!("{hour} o'clock"),
        1..=9 => format!("{hour} oh {}", cardinal(minutes, accent)),
        _ => format!("{hour} {}", cardinal(minutes, accent)),
    }
}

/// The month's name, 1 to 12.
#[must_use]
pub fn month(n: u64) -> Option<&'static str> {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    MONTHS
        .get(usize::try_from(n.checked_sub(1)?).ok()?)
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    const US: Accent = Accent::American;
    const GB: Accent = Accent::British;

    #[test]
    fn cardinals_read_in_groups_of_a_thousand() {
        assert_eq!(cardinal(0, US), "zero");
        assert_eq!(cardinal(7, US), "seven");
        assert_eq!(cardinal(42, US), "forty two");
        assert_eq!(cardinal(100, US), "one hundred");
        assert_eq!(cardinal(123, US), "one hundred twenty three");
        assert_eq!(cardinal(123, GB), "one hundred and twenty three");
        assert_eq!(cardinal(2005, GB), "two thousand and five");
        assert_eq!(cardinal(1_000_001, US), "one million one");
        assert_eq!(cardinal(u64::MAX, US).split(' ').next(), Some("eighteen"));
    }

    #[test]
    fn ordinals_change_only_the_last_word() {
        assert_eq!(ordinal(1, US), "first");
        assert_eq!(ordinal(2, US), "second");
        assert_eq!(ordinal(12, US), "twelfth");
        assert_eq!(ordinal(20, US), "twentieth");
        assert_eq!(ordinal(21, US), "twenty first");
        assert_eq!(ordinal(103, US), "one hundred third");
    }

    #[test]
    fn years_read_in_pairs() {
        assert_eq!(year(1999, US), "nineteen ninety nine");
        assert_eq!(year(2024, US), "twenty twenty four");
        assert_eq!(year(2005, US), "two thousand five");
        assert_eq!(year(2000, US), "two thousand");
        assert_eq!(year(1900, US), "nineteen hundred");
        assert_eq!(year(1105, US), "eleven oh five");
        assert_eq!(plural(&year(1990, US)), "nineteen nineties");
    }

    #[test]
    fn written_numbers_take_commas_fractions_and_signs() {
        assert_eq!(
            written("1,234", US).as_deref(),
            Some("one thousand two hundred thirty four")
        );
        assert_eq!(written("3.14", US).as_deref(), Some("three point one four"));
        assert_eq!(written("-5", US).as_deref(), Some("minus five"));
        assert_eq!(written("007", US).as_deref(), Some("zero zero seven"));
        assert_eq!(written(".5", US).as_deref(), Some("zero point five"));
        assert_eq!(written("1,23", US), None);
        assert_eq!(written("12a", US), None);
        assert_eq!(written("1.", US), None);
        assert_eq!(written("1234567890123456789012", US), None);
    }

    #[test]
    fn money_and_clocks() {
        assert_eq!(money(3, Some(50), '$', US), "three dollars and fifty cents");
        assert_eq!(money(1, None, '£', GB), "one pound");
        assert_eq!(money(2, Some(1), '€', US), "two euros and one cent");
        assert_eq!(clock(3, 30, US, false), "three thirty");
        assert_eq!(clock(3, 5, US, false), "three oh five");
        assert_eq!(clock(3, 0, US, false), "three o'clock");
        assert_eq!(clock(3, 0, US, true), "three");
        assert_eq!(month(12), Some("December"));
        assert_eq!(month(0), None);
        assert_eq!(month(13), None);
    }
}
