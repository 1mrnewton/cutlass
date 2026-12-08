//! Written text into what is said: words, letters to spell, and the
//! punctuation Kokoro hears as pauses and tone.
//!
//! Numbers become words (with commas and fractions, signs, ordinals such
//! as "21st", years, decades, percentages, money in dollars, pounds and
//! euros, clock times, dates written with slashes, and a few units after
//! a number); common abbreviations are expanded; `&`, `@`, `+` and `=`
//! are said; words written with dots between letters ("U.S.") and short
//! all-capital words with no vowel are spelled. Quotes and dashes are
//! made the ones Kokoro knows.

use super::Accent;
use super::numbers;

/// One piece of what is said.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Token {
    /// A word to look up, as written (case kept, so a capital tells a
    /// name or an acronym).
    Word(String),
    /// Letters to say one by one.
    Letters(String),
    /// Punctuation Kokoro hears: `; : , . ! ? — … " ( ) “ ”`.
    Punct(char),
}

/// The punctuation that is passed on to the model.
const KEPT: &str = ";:,.!?—…\"()“”";

/// Abbreviations said as words, with their trailing dot.
const ABBREVIATIONS: &[(&str, &str)] = &[
    ("mr.", "mister"),
    ("mrs.", "missus"),
    ("ms.", "miz"),
    ("dr.", "doctor"),
    ("prof.", "professor"),
    ("jr.", "junior"),
    ("sr.", "senior"),
    ("gen.", "general"),
    ("capt.", "captain"),
    ("lt.", "lieutenant"),
    ("col.", "colonel"),
    ("sgt.", "sergeant"),
    ("gov.", "governor"),
    ("rev.", "reverend"),
    ("ave.", "avenue"),
    ("rd.", "road"),
    ("mt.", "mount"),
    ("ft.", "fort"),
    ("vs.", "versus"),
    ("etc.", "et cetera"),
    ("approx.", "approximately"),
    ("dept.", "department"),
    ("est.", "established"),
    ("fig.", "figure"),
    ("vol.", "volume"),
    ("no.", "number"),
    ("e.g.", "for example"),
    ("i.e.", "that is"),
    ("a.m.", "A M"),
    ("p.m.", "P M"),
];

/// Units said after a number: singular, plural.
const UNITS: &[(&str, &str, &str)] = &[
    ("km", "kilometer", "kilometers"),
    ("m", "meter", "meters"),
    ("cm", "centimeter", "centimeters"),
    ("mm", "millimeter", "millimeters"),
    ("kg", "kilogram", "kilograms"),
    ("g", "gram", "grams"),
    ("mg", "milligram", "milligrams"),
    ("lb", "pound", "pounds"),
    ("lbs", "pound", "pounds"),
    ("oz", "ounce", "ounces"),
    ("ft", "foot", "feet"),
    ("mi", "mile", "miles"),
    ("mph", "mile per hour", "miles per hour"),
    ("kph", "kilometer per hour", "kilometers per hour"),
    ("km/h", "kilometer per hour", "kilometers per hour"),
    ("s", "second", "seconds"),
    ("ms", "millisecond", "milliseconds"),
    ("min", "minute", "minutes"),
    ("h", "hour", "hours"),
    ("hz", "hertz", "hertz"),
    ("khz", "kilohertz", "kilohertz"),
    ("mhz", "megahertz", "megahertz"),
    ("ghz", "gigahertz", "gigahertz"),
    ("kb", "kilobyte", "kilobytes"),
    ("mb", "megabyte", "megabytes"),
    ("gb", "gigabyte", "gigabytes"),
    ("tb", "terabyte", "terabytes"),
    ("fps", "frame per second", "frames per second"),
    ("k", "thousand", "thousand"),
    ("x", "times", "times"),
    ("°c", "degree Celsius", "degrees Celsius"),
    ("°f", "degree Fahrenheit", "degrees Fahrenheit"),
    ("°", "degree", "degrees"),
];

/// Short all-capital words read as words even though they look like
/// initials.
const ACRONYM_WORDS: &[&str] = &["NASA", "NATO", "UNESCO", "OPEC", "SCUBA", "LASER", "RADAR"];

/// `text` as what is said, in order.
#[must_use]
pub fn tokens(text: &str, accent: Accent) -> Vec<Token> {
    let text = text
        .replace(['‘', '’', '`', 'ʼ'], "'")
        .replace("...", "…")
        .replace("--", "—")
        .replace(['–', '―'], "—");
    let mut out = Vec::new();
    for chunk in text.split_whitespace() {
        chunk_tokens(chunk, accent, &mut out);
    }
    // No pause before a pause, nor one at the start.
    let mut cleaned: Vec<Token> = Vec::with_capacity(out.len());
    for token in out {
        if let Token::Punct(p) = token
            && "—,;:".contains(p)
            && matches!(cleaned.last(), None | Some(Token::Punct(_)))
        {
            continue;
        }
        cleaned.push(token);
    }
    cleaned
}

/// One run of text between spaces.
fn chunk_tokens(chunk: &str, accent: Accent, out: &mut Vec<Token>) {
    // Leading punctuation: quotes and brackets.
    let mut core = chunk;
    while let Some(c) = core.chars().next() {
        if KEPT.contains(c) && c != '.' {
            out.push(Token::Punct(c));
            core = &core[c.len_utf8()..];
        } else if "[{<'*_~".contains(c) {
            core = &core[c.len_utf8()..];
        } else {
            break;
        }
    }
    // Trailing punctuation, kept to put back after the word. A dot stays
    // on the word while it may be an abbreviation's or a decimal's.
    let mut trailing = Vec::new();
    while let Some(c) = core.chars().next_back() {
        let rest = &core[..core.len() - c.len_utf8()];
        if c == '.' && is_abbreviation(core) {
            break;
        }
        if KEPT.contains(c) {
            trailing.push(c);
            core = rest;
        } else if "]}>'*_~".contains(c) && !(c == '\'' && rest.ends_with(['s', 'S'])) {
            core = rest;
        } else {
            break;
        }
    }
    trailing.reverse();
    if !core.is_empty() {
        let before = out.len();
        core_tokens(core, accent, out);
        // An abbreviation that ends a sentence keeps its full stop.
        if out.len() > before && core.ends_with('.') && trailing.is_empty() && ends_sentence(core) {
            out.push(Token::Punct('.'));
        }
    }
    out.extend(trailing.into_iter().map(Token::Punct));
}

fn is_abbreviation(word: &str) -> bool {
    let lower = word.to_lowercase();
    ABBREVIATIONS.iter().any(|(short, _)| *short == lower) || dotted_letters(word)
}

/// Abbreviations that are usually last in a sentence when they end one.
fn ends_sentence(word: &str) -> bool {
    matches!(word.to_lowercase().as_str(), "etc." | "a.m." | "p.m.")
}

/// "U.S." or "U.S.A": single letters with dots between.
fn dotted_letters(word: &str) -> bool {
    let parts: Vec<&str> = word.trim_end_matches('.').split('.').collect();
    parts.len() >= 2
        && parts
            .iter()
            .all(|part| part.chars().count() == 1 && part.chars().all(char::is_alphabetic))
}

/// Words from a number's or an abbreviation's spelled-out form; a single
/// capital is a letter ("P M").
fn words(text: &str, out: &mut Vec<Token>) {
    out.extend(text.split_whitespace().map(|w| {
        if w.len() == 1 && w.chars().all(|c| c.is_ascii_uppercase()) {
            Token::Letters(w.to_owned())
        } else {
            Token::Word(w.to_owned())
        }
    }));
}

/// A chunk without its outer punctuation.
fn core_tokens(core: &str, accent: Accent, out: &mut Vec<Token>) {
    let lower = core.to_lowercase();
    if let Some((_, said)) = ABBREVIATIONS.iter().find(|(short, _)| *short == lower) {
        words(said, out);
        return;
    }
    if dotted_letters(core) {
        out.push(Token::Letters(
            core.chars().filter(|c| c.is_alphabetic()).collect(),
        ));
        return;
    }
    if let Some(said) = number_like(core, accent) {
        words(&said, out);
        return;
    }
    // Pieces joined by hyphens or slashes are said one after another.
    if core.contains(['-', '/']) && core.chars().any(char::is_alphanumeric) {
        let range = core.split('-').collect::<Vec<_>>();
        if range.len() == 2 && range.iter().all(|p| numbers::written(p, accent).is_some()) {
            core_tokens(range[0], accent, out);
            out.push(Token::Word("to".to_owned()));
            core_tokens(range[1], accent, out);
            return;
        }
        for piece in core.split(['-', '/']).filter(|p| !p.is_empty()) {
            core_tokens(piece, accent, out);
        }
        return;
    }
    // A symbol on its own.
    let symbol = match core {
        "&" => Some("and"),
        "@" => Some("at"),
        "+" => Some("plus"),
        "=" => Some("equals"),
        "%" => Some("percent"),
        "#" => Some("number"),
        _ => None,
    };
    if let Some(symbol) = symbol {
        out.push(Token::Word(symbol.to_owned()));
        return;
    }
    // Letters and digits run together ("mp3", "4k"): each run on its own.
    let has_digit = core.chars().any(|c| c.is_ascii_digit());
    let has_letter = core.chars().any(char::is_alphabetic);
    if has_digit && has_letter {
        let mut run = String::new();
        let mut digit = None;
        for c in core.chars() {
            let is_digit = c.is_ascii_digit();
            if digit.is_some_and(|d| d != is_digit) {
                mixed_run(&run, accent, out);
                run.clear();
            }
            digit = Some(is_digit);
            run.push(c);
        }
        mixed_run(&run, accent, out);
        return;
    }
    if has_digit {
        // Digits with other marks between: each digit run as a number.
        for run in core
            .split(|c: char| !c.is_ascii_digit())
            .filter(|r| !r.is_empty())
        {
            let said = numbers::written(run, accent).unwrap_or_else(|| numbers::digits(run));
            words(&said, out);
        }
        return;
    }
    let word: String = core
        .chars()
        .filter(|c| c.is_alphabetic() || *c == '\'')
        .collect();
    if word.is_empty() {
        return;
    }
    if initials(&word) {
        out.push(Token::Letters(word));
    } else {
        out.push(Token::Word(word));
    }
}

/// One run of a word that mixes letters and digits: short letter runs
/// are spelled ("mp3", "4K").
fn mixed_run(run: &str, accent: Accent, out: &mut Vec<Token>) {
    if run.chars().all(char::is_alphabetic) && run.chars().count() <= 3 {
        out.push(Token::Letters(run.to_uppercase()));
    } else {
        core_tokens(run, accent, out);
    }
}

/// An all-capital word of two to five letters with no vowel, or one
/// short enough to be initials ("TV", "FBI", "USA"), that is not a known
/// word-like acronym.
fn initials(word: &str) -> bool {
    let letters = word.chars().count();
    if letters < 2 || !word.chars().all(|c| c.is_ascii_uppercase()) {
        return false;
    }
    if ACRONYM_WORDS.contains(&word) {
        return false;
    }
    let vowels = word.chars().filter(|c| "AEIOU".contains(*c)).count();
    letters <= 3 || vowels == 0
}

/// Numbers in their written forms, said; `None` when `core` is not one.
fn number_like(core: &str, accent: Accent) -> Option<String> {
    let lower = core.to_lowercase();
    // Money: $3.50, £20, €1,000, $5m, $2bn.
    if let Some(symbol) = core.chars().next().filter(|c| "$£€".contains(*c)) {
        let rest = &core[symbol.len_utf8()..];
        let (amount, scale) = match rest.to_lowercase() {
            r if r.ends_with("bn") => (&rest[..rest.len() - 2], Some("billion")),
            r if r.ends_with('b') => (&rest[..rest.len() - 1], Some("billion")),
            r if r.ends_with('m') => (&rest[..rest.len() - 1], Some("million")),
            r if r.ends_with('k') => (&rest[..rest.len() - 1], Some("thousand")),
            _ => (rest, None),
        };
        let plain: String = amount.chars().filter(|c| *c != ',').collect();
        if let Some(scale) = scale {
            let said = numbers::written(amount, accent)?;
            let unit = numbers::money(2, None, symbol, accent);
            let unit = unit.rsplit(' ').next().unwrap_or_default();
            return Some(format!("{said} {scale} {unit}"));
        }
        let (whole, cents) = match plain.split_once('.') {
            Some((whole, cents)) if cents.len() == 2 => (whole, Some(cents.parse().ok()?)),
            Some(_) => return None,
            None => (plain.as_str(), None),
        };
        numbers::written(amount.split('.').next().unwrap_or_default(), accent)?;
        let whole = if whole.is_empty() {
            0
        } else {
            whole.parse().ok()?
        };
        return Some(numbers::money(whole, cents, symbol, accent));
    }
    // A percentage.
    if let Some(number) = core.strip_suffix('%') {
        return Some(format!("{} percent", numbers::written(number, accent)?));
    }
    // A clock time: 3:30, 10:05pm.
    if let Some((hours, minutes)) = lower.split_once(':') {
        let (minutes, suffix) = match minutes
            .strip_suffix("pm")
            .or_else(|| minutes.strip_suffix("p.m."))
        {
            Some(m) => (m, Some("P M")),
            None => match minutes
                .strip_suffix("am")
                .or_else(|| minutes.strip_suffix("a.m."))
            {
                Some(m) => (m, Some("A M")),
                None => (minutes, None),
            },
        };
        if (1..=2).contains(&hours.len())
            && minutes.len() == 2
            && hours
                .bytes()
                .chain(minutes.bytes())
                .all(|b| b.is_ascii_digit())
        {
            let (h, m): (u64, u64) = (hours.parse().ok()?, minutes.parse().ok()?);
            if h < 24 && m < 60 {
                let said = numbers::clock(h, m, accent, suffix.is_some());
                return Some(match suffix {
                    Some(suffix) => format!("{said} {suffix}"),
                    None => said,
                });
            }
        }
        return None;
    }
    // A date: 12/25/2024 (month first in American English, day first in
    // British).
    let parts: Vec<&str> = core.split('/').collect();
    if parts.len() == 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        let (a, b, year): (u64, u64, u64) = (
            parts[0].parse().ok()?,
            parts[1].parse().ok()?,
            parts[2].parse().ok()?,
        );
        let (month, day) = if accent == Accent::British {
            (b, a)
        } else {
            (a, b)
        };
        let month = numbers::month(month)?;
        if !(1..=31).contains(&day) {
            return None;
        }
        let year = if parts[2].len() == 2 {
            2000 + year
        } else {
            year
        };
        let day = numbers::ordinal(day, accent);
        let year = numbers::year(year, accent);
        return Some(if accent == Accent::British {
            format!("the {day} of {month} {year}")
        } else {
            format!("{month} {day} {year}")
        });
    }
    // An ordinal: 1st, 22nd, 103rd, 4th.
    for suffix in ["st", "nd", "rd", "th"] {
        if let Some(number) = lower.strip_suffix(suffix)
            && !number.is_empty()
            && number.bytes().all(|b| b.is_ascii_digit() || b == b',')
        {
            let n: String = number.chars().filter(|c| *c != ',').collect();
            return Some(numbers::ordinal(n.parse().ok()?, accent));
        }
    }
    // A decade: 1990s, '90s, 90s.
    if let Some(decade) = lower.strip_suffix('s').or_else(|| lower.strip_suffix("'s")) {
        let digits = decade.trim_start_matches('\'');
        if digits.bytes().all(|b| b.is_ascii_digit()) && digits.ends_with('0') {
            match digits.len() {
                4 => {
                    return Some(numbers::plural(&numbers::year(
                        digits.parse().ok()?,
                        accent,
                    )));
                }
                2 => {
                    return Some(numbers::plural(&numbers::cardinal(
                        digits.parse().ok()?,
                        accent,
                    )));
                }
                _ => {}
            }
        }
    }
    // A number and a unit: 5km, 10k, 2x, 30fps.
    let split = lower
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_digit() || *c == '.' || *c == ','))
        .map(|(at, _)| at);
    if let Some(at) = split.filter(|at| *at > 0) {
        let (number, unit) = lower.split_at(at);
        if let Some((_, one, many)) = UNITS.iter().find(|(short, _, _)| *short == unit) {
            let said = numbers::written(number, accent)?;
            let unit = if number == "1" { one } else { many };
            return Some(format!("{said} {unit}"));
        }
        return None;
    }
    // A plain number: a year when it looks like one.
    if core.len() == 4 && core.bytes().all(|b| b.is_ascii_digit()) && !core.starts_with('0') {
        let n: u64 = core.parse().ok()?;
        if (1100..2100).contains(&n) {
            return Some(numbers::year(n, accent));
        }
    }
    numbers::written(core, accent)
}

#[cfg(test)]
mod tests {
    use super::*;

    const US: Accent = Accent::American;
    const GB: Accent = Accent::British;

    /// The tokens as one line: words as they are, letters in angle
    /// brackets, punctuation as itself.
    fn said(text: &str, accent: Accent) -> String {
        tokens(text, accent)
            .iter()
            .map(|token| match token {
                Token::Word(word) => word.clone(),
                Token::Letters(letters) => format!("<{letters}>"),
                Token::Punct(p) => p.to_string(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn words_and_punctuation_pass_through() {
        assert_eq!(said("Hello, world!", US), "Hello , world !");
        assert_eq!(said("“Quoted” (aside)...", US), "“ Quoted ” ( aside ) …");
        assert_eq!(said("don’t stop -- ever", US), "don't stop — ever");
        assert_eq!(said("", US), "");
        assert_eq!(said(" , leading", US), "leading");
    }

    #[test]
    fn numbers_money_and_times_are_said() {
        assert_eq!(
            said("I have $250.", US),
            "I have two hundred fifty dollars ."
        );
        assert_eq!(said("£3.50", GB), "three pounds and fifty pence");
        assert_eq!(said("$5m", US), "five million dollars");
        assert_eq!(said("50% off", US), "fifty percent off");
        assert_eq!(said("at 3:30pm", US), "at three thirty <P> <M>");
        assert_eq!(said("at 10:00", US), "at ten o'clock");
        assert_eq!(said("the 21st", US), "the twenty first");
        assert_eq!(said("in 1999", US), "in nineteen ninety nine");
        assert_eq!(said("the 1990s", US), "the nineteen nineties");
        assert_eq!(
            said("1,234,567", US),
            "one million two hundred thirty four thousand five hundred sixty seven"
        );
        assert_eq!(said("pi is 3.14", US), "pi is three point one four");
        assert_eq!(said("5km", US), "five kilometers");
        assert_eq!(said("pages 10-20", US), "pages ten to twenty");
    }

    #[test]
    fn dates_follow_the_accent() {
        assert_eq!(
            said("12/25/2024", US),
            "December twenty fifth twenty twenty four"
        );
        assert_eq!(
            said("25/12/2024", GB),
            "the twenty fifth of December twenty twenty four"
        );
        // No thirteenth month: read as numbers.
        assert_eq!(
            said("13/25/2024", US),
            "thirteen twenty five twenty twenty four"
        );
    }

    #[test]
    fn abbreviations_initials_and_symbols() {
        assert_eq!(said("Dr. Smith", US), "doctor Smith");
        assert_eq!(said("cats, dogs, etc.", US), "cats , dogs , et cetera .");
        assert_eq!(said("the U.S. army", US), "the <US> army");
        assert_eq!(said("the FBI and NASA", US), "the <FBI> and NASA");
        assert_eq!(said("rock & roll", US), "rock and roll");
        assert_eq!(said("an mp3 file", US), "an <MP> three file");
        assert_eq!(said("e.g. this", US), "for example this");
        assert_eq!(said("well-known", US), "well known");
    }
}
