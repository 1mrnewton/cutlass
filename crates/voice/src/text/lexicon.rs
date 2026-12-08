//! The pronouncing dictionary and the step from its ARPAbet phones to the
//! phoneme letters Kokoro was trained on.
//!
//! The dictionary is CMUdict (Carnegie Mellon University, BSD-style
//! licence), American English. British English is made from the same
//! entries by rule: no `r` before a consonant or at the end of a word, the
//! long vowels marked with `ː`, `ɒ` for the short "o", the "bath" words
//! with `ɑː`. That is an approximation of a British dictionary, not one.
//!
//! The letters follow the conventions of Kokoro's own front end (misaki,
//! Apache-2.0, `EN_PHONES.md`): a stress mark sits right before its
//! vowel, the diphthongs are single capitals (`A` "ay", `I` "eye", `O`
//! American "oh", `Q` British "oh", `W` "ow", `Y` "oy"), `ʤ` and `ʧ` are
//! one letter, `ᵊ` is the small schwa of "pixel" and "button", and
//! American English has the flap `ɾ` of "butter" and `ᵻ` of "boxes".

use std::collections::HashMap;

use super::Accent;

/// The ARPAbet phones, in the order the G2P model numbers them.
pub const PHONES: [&str; 39] = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH",
    "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH",
    "UW", "V", "W", "Y", "Z", "ZH",
];

/// One phone: its index in [`PHONES`], and for a vowel its stress (0
/// none, 1 primary, 2 secondary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phone {
    pub base: u8,
    pub stress: Option<u8>,
}

impl Phone {
    /// A phone from ARPAbet such as `AH0` or `T`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let (name, stress) = match text.as_bytes().last() {
            Some(digit @ b'0'..=b'2') => (&text[..text.len() - 1], Some(digit - b'0')),
            _ => (text, None),
        };
        let base = PHONES.iter().position(|phone| *phone == name)?;
        let phone = Self {
            base: u8::try_from(base).ok()?,
            stress,
        };
        // A vowel always has a stress; a consonant never does.
        match (phone.is_vowel(), stress) {
            (true, None) => Some(Self {
                stress: Some(0),
                ..phone
            }),
            (false, Some(_)) => None,
            _ => Some(phone),
        }
    }

    fn name(self) -> &'static str {
        PHONES[usize::from(self.base)]
    }

    /// Whether it is a vowel.
    #[must_use]
    pub fn is_vowel(self) -> bool {
        matches!(
            self.name(),
            "AA" | "AE"
                | "AH"
                | "AO"
                | "AW"
                | "AY"
                | "EH"
                | "ER"
                | "EY"
                | "IH"
                | "IY"
                | "OW"
                | "OY"
                | "UH"
                | "UW"
        )
    }

    fn is(self, name: &str) -> bool {
        self.name() == name
    }

    fn unstressed_vowel(self) -> bool {
        self.stress == Some(0)
    }
}

/// Phones from ARPAbet separated by spaces: `HH AH0 L OW1`.
#[must_use]
pub fn arpabet(text: &str) -> Option<Vec<Phone>> {
    text.split_whitespace().map(Phone::parse).collect()
}

/// Words and their first pronunciation. Variants (`read(2)`) are kept
/// apart for the words whose sense picks one ([`Lexicon::variant`]).
#[derive(Default)]
pub struct Lexicon {
    words: HashMap<String, Vec<Phone>>,
    variants: HashMap<String, Vec<Vec<Phone>>>,
}

impl Lexicon {
    /// Reads CMUdict's text: `word PH ON ES`, an optional `# comment`, a
    /// variant as `word(2)`. Lines that do not read are skipped.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut lexicon = Self::default();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            let Some((word, phones)) = line.split_once(' ') else {
                continue;
            };
            let Some(phones) = arpabet(phones) else {
                continue;
            };
            let (word, variant) = match word.split_once('(') {
                Some((word, _)) => (word, true),
                None => (word, false),
            };
            let word = word.to_lowercase();
            if !variant {
                lexicon.words.entry(word.clone()).or_insert(phones.clone());
            }
            lexicon.variants.entry(word).or_default().push(phones);
        }
        lexicon
    }

    /// The first pronunciation of `word`, in lower case.
    #[must_use]
    pub fn get(&self, word: &str) -> Option<&[Phone]> {
        self.words.get(word).map(Vec::as_slice)
    }

    /// Every pronunciation of `word`, the first first.
    #[must_use]
    pub fn variant(&self, word: &str) -> &[Vec<Phone>] {
        self.variants.get(word).map_or(&[], Vec::as_slice)
    }

    /// How many words it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Whether it holds none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// The "bath" words a British speaker says with `ɑː` where an American
/// says `æ`.
const BATH: &[&str] = &[
    "after",
    "afternoon",
    "answer",
    "ask",
    "aunt",
    "bath",
    "can't",
    "castle",
    "chance",
    "class",
    "dance",
    "demand",
    "example",
    "fast",
    "father",
    "glass",
    "grass",
    "half",
    "last",
    "laugh",
    "mask",
    "pass",
    "past",
    "path",
    "plant",
    "rather",
    "shan't",
    "staff",
    "task",
    "vast",
];

fn bath_word(word: &str) -> bool {
    let stem = word
        .strip_suffix("ing")
        .or_else(|| word.strip_suffix("ed"))
        .or_else(|| word.strip_suffix("es"))
        .or_else(|| word.strip_suffix('s'))
        .unwrap_or(word);
    BATH.contains(&word) || BATH.contains(&stem)
}

/// `word`'s phones as Kokoro's letters in `accent`. `word` is its spelling
/// in lower case, which the British rules look at.
#[must_use]
pub fn kokoro(word: &str, phones: &[Phone], accent: Accent) -> String {
    let mut out = String::new();
    let last = phones.len().saturating_sub(1);
    for (i, &phone) in phones.iter().enumerate() {
        let before = i.checked_sub(1).map(|j| phones[j]);
        let after = phones.get(i + 1).copied();
        let after_after = phones.get(i + 2).copied();
        if phone.is_vowel() {
            match phone.stress {
                Some(1) => out.push('ˈ'),
                Some(2) => out.push('ˌ'),
                _ => {}
            }
            if small_schwa(phones, i) {
                out.push('ᵊ');
                continue;
            }
            // A British r that is not said leaves its vowel long.
            let r_after = after.is_some_and(|a| a.is("R"))
                && (accent == Accent::American || !after_after.is_some_and(Phone::is_vowel));
            out.push_str(vowel(
                word,
                phone,
                before,
                after,
                r_after,
                i + 1 == last,
                accent,
            ));
            continue;
        }
        if phone.is("R") && accent == Accent::British {
            // Not rhotic: an r is said only before a vowel.
            if !after.is_some_and(Phone::is_vowel) {
                continue;
            }
        }
        if phone.is("T") && accent == Accent::American && flapped(phones, i) {
            out.push('ɾ');
            continue;
        }
        out.push_str(consonant(phone));
    }
    out
}

/// The small schwa of "pixel", "models" and "button": an unstressed
/// vowel after a consonant, before an L that ends the word or comes only
/// before its last consonant, or between T or D and a last N.
fn small_schwa(phones: &[Phone], i: usize) -> bool {
    let phone = phones[i];
    let last = phones.len() - 1;
    if !(phone.is("AH") || phone.is("IH")) || !phone.unstressed_vowel() || i == 0 {
        return false;
    }
    let before = phones[i - 1];
    if before.is_vowel() {
        return false;
    }
    match phones.get(i + 1) {
        Some(l) if l.is("L") => i + 1 == last || (i + 2 == last && !phones[last].is_vowel()),
        Some(n) if n.is("N") => i + 1 == last && (before.is("T") || before.is("D")),
        _ => false,
    }
}

/// The American flap: a T after a vowel (or a vowel's R) and before an
/// unstressed vowel, as in "butter", "city" and "party".
/// Not before the small schwa of "button", where the T stays.
fn flapped(phones: &[Phone], i: usize) -> bool {
    let (Some(before), Some(after)) = (
        i.checked_sub(1).and_then(|j| phones.get(j)),
        phones.get(i + 1),
    ) else {
        return false;
    };
    let button = small_schwa(phones, i + 1) && phones.get(i + 2).is_some_and(|n| n.is("N"));
    (before.is_vowel() || before.is("R")) && after.is_vowel() && after.unstressed_vowel() && !button
}

fn vowel(
    word: &str,
    phone: Phone,
    before: Option<Phone>,
    after: Option<Phone>,
    r_after: bool,
    second_last: bool,
    accent: Accent,
) -> &'static str {
    let stressed = !phone.unstressed_vowel();
    // "boxes", "wanted": the -es and -ed endings.
    let ending = second_last
        && (phone.is("IH") || phone.is("AH"))
        && !stressed
        && match (before, after) {
            (Some(b), Some(a)) if a.is("Z") => {
                ["S", "Z", "SH", "ZH", "CH", "JH"].iter().any(|s| b.is(s))
            }
            (Some(b), Some(a)) if a.is("D") => b.is("T") || b.is("D"),
            _ => false,
        };
    let british = accent == Accent::British;
    if ending && !british {
        return "ᵻ";
    }
    match phone.name() {
        "AA" if british && (r_after || !word.contains('o')) => "ɑː",
        "AA" if british => "ɒ",
        "AA" => "ɑ",
        "AE" if british && bath_word(word) => "ɑː",
        "AE" if british => "a",
        "AE" => "æ",
        "AH" if stressed => "ʌ",
        "AH" => "ə",
        "AO" if british && (r_after || long_o(word)) => "ɔː",
        "AO" if british => "ɒ",
        "AO" => "ɔ",
        "AW" => "W",
        "AY" => "I",
        "EH" if british && r_after => "ɛː",
        "EH" => "ɛ",
        "ER" if british && stressed => "ɜː",
        "ER" if british => "ə",
        "ER" if stressed => "ɜɹ",
        "ER" => "əɹ",
        "EY" => "A",
        "IH" if british && r_after => "ɪə",
        "IH" => "ɪ",
        "IY" if british && r_after => "ɪə",
        "IY" if british && stressed => "iː",
        "IY" => "i",
        "OW" if british => "Q",
        "OW" => "O",
        "OY" => "Y",
        "UH" if british && r_after => "ʊə",
        "UH" => "ʊ",
        "UW" if british && stressed => "uː",
        "UW" => "u",
        _ => "",
    }
}

/// Spellings where a British speaker keeps the long `ɔː` of "law",
/// "caught", "all", "thought" and "more".
fn long_o(word: &str) -> bool {
    ["aw", "au", "al", "ough", "oar", "oor", "our", "ore", "or"]
        .iter()
        .any(|spelling| word.contains(spelling))
}

fn consonant(phone: Phone) -> &'static str {
    match phone.name() {
        "B" => "b",
        "CH" => "ʧ",
        "D" => "d",
        "DH" => "ð",
        "F" => "f",
        "G" => "ɡ",
        "HH" => "h",
        "JH" => "ʤ",
        "K" => "k",
        "L" => "l",
        "M" => "m",
        "N" => "n",
        "NG" => "ŋ",
        "P" => "p",
        "R" => "ɹ",
        "S" => "s",
        "SH" => "ʃ",
        "T" => "t",
        "TH" => "θ",
        "V" => "v",
        "W" => "w",
        "Y" => "j",
        "Z" => "z",
        "ZH" => "ʒ",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const US: Accent = Accent::American;
    const GB: Accent = Accent::British;

    fn say(word: &str, arpa: &str, accent: Accent) -> String {
        kokoro(word, &arpabet(arpa).unwrap(), accent)
    }

    #[test]
    fn phones_parse_with_their_stress() {
        assert_eq!(
            Phone::parse("AH0"),
            Some(Phone {
                base: 2,
                stress: Some(0)
            })
        );
        assert_eq!(Phone::parse("T").unwrap().stress, None);
        assert_eq!(Phone::parse("UW").unwrap().stress, Some(0));
        assert_eq!(Phone::parse("T1"), None);
        assert_eq!(Phone::parse("XX"), None);
    }

    #[test]
    fn the_dictionary_keeps_the_first_entry_and_every_variant() {
        let lexicon = Lexicon::parse(
            ";;; a comment\nread R EH1 D\nread(2) R IY1 D\nAalborg AO1 L B AO0 R G # place\nbad XX\n",
        );
        assert_eq!(lexicon.len(), 2);
        assert_eq!(lexicon.get("read"), arpabet("R EH1 D").as_deref());
        assert_eq!(lexicon.variant("read").len(), 2);
        assert!(lexicon.get("aalborg").is_some());
        assert!(lexicon.get("bad").is_none());
    }

    #[test]
    fn american_letters_follow_kokoros_conventions() {
        assert_eq!(say("hello", "HH AH0 L OW1", US), "həlˈO");
        assert_eq!(say("world", "W ER1 L D", US), "wˈɜɹld");
        assert_eq!(say("butter", "B AH1 T ER0", US), "bˈʌɾəɹ");
        assert_eq!(say("city", "S IH1 T IY0", US), "sˈɪɾi");
        assert_eq!(say("party", "P AA1 R T IY0", US), "pˈɑɹɾi");
        assert_eq!(say("winter", "W IH1 N T ER0", US), "wˈɪntəɹ");
        assert_eq!(say("pixel", "P IH1 K S AH0 L", US), "pˈɪksᵊl");
        assert_eq!(say("little", "L IH1 T AH0 L", US), "lˈɪɾᵊl");
        assert_eq!(say("button", "B AH1 T AH0 N", US), "bˈʌtᵊn");
        assert_eq!(say("boxes", "B AA1 K S AH0 Z", US), "bˈɑksᵻz");
        assert_eq!(say("wanted", "W AO1 N T IH0 D", US), "wˈɔntᵻd");
        assert_eq!(say("judge", "JH AH1 JH", US), "ʤˈʌʤ");
        assert_eq!(say("attack", "AH0 T AE1 K", US), "ətˈæk");
    }

    #[test]
    fn british_letters_drop_the_r_and_lengthen() {
        assert_eq!(say("hello", "HH AH0 L OW1", GB), "həlˈQ");
        assert_eq!(say("car", "K AA1 R", GB), "kˈɑː");
        assert_eq!(say("hot", "HH AA1 T", GB), "hˈɒt");
        assert_eq!(say("father", "F AA1 DH ER0", GB), "fˈɑːðə");
        assert_eq!(say("bath", "B AE1 TH", GB), "bˈɑːθ");
        assert_eq!(say("cat", "K AE1 T", GB), "kˈat");
        assert_eq!(say("hair", "HH EH1 R", GB), "hˈɛː");
        assert_eq!(say("near", "N IH1 R", GB), "nˈɪə");
        assert_eq!(say("law", "L AO1", GB), "lˈɔː");
        assert_eq!(say("dog", "D AO1 G", GB), "dˈɒɡ");
        assert_eq!(say("world", "W ER1 L D", GB), "wˈɜːld");
        assert_eq!(say("better", "B EH1 T ER0", GB), "bˈɛtə");
        assert_eq!(say("very", "V EH1 R IY0", GB), "vˈɛɹi");
    }
}
