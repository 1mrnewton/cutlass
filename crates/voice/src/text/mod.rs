//! English text into Kokoro's phoneme letters.
//!
//! [`normalize`] turns the text into words, letters and punctuation. Each
//! word is looked up in the dictionary ([`lexicon`], CMUdict); a word it
//! does not have is tried as a possessive, a plural or a contraction of
//! one it has, and otherwise spelled to phones by the small network in
//! [`g2p`]. The phones become Kokoro's letters ([`lexicon::kokoro`]); a
//! few short words take their weak forms, and words such as "record" and
//! "read" pick their sense from the word before.
//!
//! [`Phonemizer::sentences`] cuts the result into pieces Kokoro takes in
//! one pass: whole sentences while they fit, then at the last clause mark
//! that does, then at the last space.

pub mod g2p;
pub mod lexicon;
pub mod normalize;
pub mod numbers;

use g2p::G2p;
use lexicon::{Lexicon, Phone, arpabet, kokoro};
use normalize::Token;

/// Which English.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Accent {
    #[default]
    American,
    British,
}

/// The most phoneme letters Kokoro takes in one pass (its context of 512
/// less the two ends).
pub const MOST: usize = 510;

/// The letters as ARPAbet, for saying a word letter by letter.
const LETTER_NAMES: [&str; 26] = [
    "EY1",
    "B IY1",
    "S IY1",
    "D IY1",
    "IY1",
    "EH1 F",
    "JH IY1",
    "EY1 CH",
    "AY1",
    "JH EY1",
    "K EY1",
    "EH1 L",
    "EH1 M",
    "EH1 N",
    "OW1",
    "P IY1",
    "K Y UW1",
    "AA1 R",
    "EH1 S",
    "T IY1",
    "Y UW1",
    "V IY1",
    "D AH1 B AH0 L Y UW0",
    "EH1 K S",
    "W AY1",
    "Z IY1",
];

/// Short words said without stress in running speech.
const WEAK: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "nor", "of", "to", "in", "on", "at", "by", "for", "from",
    "with", "as", "is", "am", "are", "was", "were", "be", "been", "has", "have", "had", "do",
    "does", "it", "its", "he", "him", "his", "she", "her", "we", "us", "our", "they", "them",
    "their", "you", "your", "me", "my", "than", "that", "if", "can", "will", "would", "shall",
    "should", "could", "there",
];

/// Words after which the next is likely a verb.
const BEFORE_VERB: &[&str] = &[
    "to", "will", "would", "can", "could", "should", "shall", "may", "might", "must", "do", "does",
    "did", "don't", "doesn't", "didn't", "won't", "can't", "i", "you", "we", "they", "please",
    "let's", "not", "and",
];
/// Words after which the next is likely a noun.
const BEFORE_NOUN: &[&str] = &[
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our",
    "their", "of", "no", "every", "each", "some", "any", "new", "old", "good", "on", "in", "for",
];
/// Words after which "read" is its past.
const BEFORE_PAST: &[&str] = &[
    "had", "has", "have", "was", "were", "been", "being", "is", "are", "i've", "you've", "we've",
    "they've", "he's", "she's",
];

/// What turns text into phoneme letters: the dictionary and, for words
/// it lacks, the network.
pub struct Phonemizer {
    lexicon: Lexicon,
    g2p: Option<G2p>,
    accent: Accent,
}

impl Phonemizer {
    /// A phonemizer from a dictionary and, when there is one, the network
    /// for unknown words; without it an unknown word is spelled letter by
    /// letter.
    #[must_use]
    pub fn new(lexicon: Lexicon, g2p: Option<G2p>, accent: Accent) -> Self {
        Self {
            lexicon,
            g2p,
            accent,
        }
    }

    /// The same dictionary and network for another accent.
    pub fn set_accent(&mut self, accent: Accent) {
        self.accent = accent;
    }

    /// The accent it speaks.
    #[must_use]
    pub fn accent(&self) -> Accent {
        self.accent
    }

    /// `text` as phoneme letters: words with a space between, punctuation
    /// after its word.
    #[must_use]
    pub fn phonemes(&self, text: &str) -> String {
        let tokens = normalize::tokens(text, self.accent);
        let mut out = String::new();
        let mut previous: Option<String> = None;
        for (i, token) in tokens.iter().enumerate() {
            let said = match token {
                Token::Punct(p) => {
                    // Opening marks take a space before; closing ones none.
                    if "(“".contains(*p) && !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push(*p);
                    if !"(“".contains(*p) {
                        previous = None;
                    }
                    continue;
                }
                Token::Letters(letters) => self.spell(letters),
                Token::Word(word) => {
                    let next = tokens[i + 1..].iter().find_map(|t| match t {
                        Token::Word(w) => Some(w.as_str()),
                        Token::Letters(l) => Some(l.as_str()),
                        Token::Punct(_) => None,
                    });
                    let lower = word.to_lowercase();
                    let said = self.word(&lower, previous.as_deref(), next);
                    previous = Some(lower);
                    said
                }
            };
            if said.is_empty() {
                continue;
            }
            if !out.is_empty() && !out.ends_with(['(', '“', ' ']) {
                out.push(' ');
            }
            out.push_str(&said);
        }
        out
    }

    /// `text` in pieces of at most [`MOST`] letters, each a whole
    /// sentence or several when they fit, cut at a clause mark or a space
    /// when one sentence does not.
    #[must_use]
    pub fn sentences(&self, text: &str) -> Vec<String> {
        self.pieces(text, Pieces::Fitting)
    }

    /// `text` in the pieces the model says one pass each: as
    /// [`Self::sentences`], or one sentence each.
    #[must_use]
    pub fn pieces(&self, text: &str, pieces: Pieces) -> Vec<String> {
        let phonemes = self.phonemes(text);
        match pieces {
            Pieces::Fitting => split(&phonemes, MOST),
            Pieces::Sentence => split_sentences(&phonemes, MOST),
        }
    }

    /// Letters said one by one.
    fn spell(&self, letters: &str) -> String {
        letters
            .chars()
            .filter_map(|c| {
                let index = (c.to_ascii_lowercase() as usize).checked_sub('a' as usize)?;
                let phones = arpabet(LETTER_NAMES.get(index)?)?;
                Some(kokoro(&c.to_string(), &phones, self.accent))
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// One word in lower case, with the words around it.
    fn word(&self, word: &str, previous: Option<&str>, next: Option<&str>) -> String {
        let next_vowel =
            next.is_some_and(|n| n.chars().next().is_some_and(|c| "aeiouAEIOU".contains(c)));
        // The weak forms Kokoro's own front end writes.
        match word {
            "the" => return if next_vowel { "ði" } else { "ðə" }.to_owned(),
            "a" => return "ɐ".to_owned(),
            "an" => return "ɐn".to_owned(),
            "to" => return if next_vowel { "tʊ" } else { "tə" }.to_owned(),
            "i" => return "ˌI".to_owned(),
            _ => {}
        }
        let Some(phones) = self.phones(word, previous) else {
            return self.spell(word);
        };
        let said = kokoro(word, &phones, self.accent);
        if WEAK.contains(&word) {
            return said.replace(['ˈ', 'ˌ'], "");
        }
        said
    }

    /// The phones of `word`: from the dictionary, picked by sense where it
    /// has several; from a word it has plus an ending; or from the
    /// network.
    fn phones(&self, word: &str, previous: Option<&str>) -> Option<Vec<Phone>> {
        if let Some(phones) = self.sense(word, previous) {
            return Some(phones);
        }
        if let Some(phones) = self.lexicon.get(word) {
            return Some(phones.to_vec());
        }
        if let Some(phones) = self.ending(word) {
            return Some(phones);
        }
        let letters: String = word.chars().filter(char::is_ascii_lowercase).collect();
        if letters.is_empty() {
            return None;
        }
        if let Some(phones) = self.lexicon.get(&letters) {
            return Some(phones.to_vec());
        }
        let g2p = self.g2p.as_ref()?;
        match g2p.predict(&letters) {
            Ok(phones) if !phones.is_empty() => Some(phones),
            Ok(_) => None,
            Err(error) => {
                cutlass_logger::warn!("the spelling network failed on a word: {error:?}");
                None
            }
        }
    }

    /// For a word whose dictionary entries differ in sense, the one the
    /// word before points to.
    fn sense(&self, word: &str, previous: Option<&str>) -> Option<Vec<Phone>> {
        let variants = self.lexicon.variant(word);
        if variants.len() < 2 {
            return None;
        }
        let previous = previous.unwrap_or_default();
        let has = |arpa: &str| {
            let wanted = arpabet(arpa)?;
            variants.iter().find(|v| **v == wanted).cloned()
        };
        let verb = BEFORE_VERB.contains(&previous);
        let noun = BEFORE_NOUN.contains(&previous);
        match word {
            "read" => {
                return if BEFORE_PAST.contains(&previous) {
                    has("R EH1 D")
                } else {
                    has("R IY1 D")
                };
            }
            "live" if verb => return has("L IH1 V"),
            "lives" if noun => return has("L AY1 V Z"),
            "close" if verb => return has("K L OW1 Z"),
            "use" if verb => return has("Y UW1 Z"),
            "lead" if verb => return has("L IY1 D"),
            "wind" if noun => return has("W IH1 N D"),
            "tear" if noun => return has("T IH1 R"),
            "does" | "wound" | "bow" | "minute" | "polish" => return None,
            _ => {}
        }
        if !(verb || noun) {
            return None;
        }
        // Noun and verb pairs that move the stress ("record", "present"):
        // the noun stresses earlier.
        let first_stress = |phones: &[Phone]| {
            phones
                .iter()
                .filter(|p| p.is_vowel())
                .position(|p| p.stress == Some(1))
        };
        let syllables = |phones: &[Phone]| phones.iter().filter(|p| p.is_vowel()).count();
        let base = syllables(&variants[0]);
        if base < 2 {
            return None;
        }
        let mut pair: Vec<&Vec<Phone>> = variants
            .iter()
            .filter(|v| syllables(v) == base && first_stress(v).is_some())
            .collect();
        pair.sort_by_key(|v| first_stress(v));
        let (first, last) = (pair.first()?, pair.last()?);
        if first_stress(first) == first_stress(last) {
            return None;
        }
        Some(if noun { first } else { last }.to_vec())
    }

    /// A word the dictionary lacks made from one it has: "cat's", "cats'",
    /// "jobs", "we'll", "they're".
    fn ending(&self, word: &str) -> Option<Vec<Phone>> {
        for (suffix, add) in [
            ("'ll", "L"),
            ("'re", "ER0"),
            ("'ve", "V"),
            ("'d", "D"),
            ("n't", "AH0 N T"),
        ] {
            if let Some(stem) = word.strip_suffix(suffix)
                && let Some(phones) = self.lexicon.get(stem)
            {
                let mut phones = phones.to_vec();
                phones.extend(arpabet(add)?);
                return Some(phones);
            }
        }
        let stem = word
            .strip_suffix("'s")
            .or_else(|| word.strip_suffix("s'"))
            .or_else(|| {
                word.strip_suffix("es")
                    .filter(|s| self.lexicon.get(s).is_some())
            })
            .or_else(|| word.strip_suffix('s'))?;
        let mut phones = self.lexicon.get(stem)?.to_vec();
        let last = phones.last().copied()?;
        let sibilant = ["S", "Z", "SH", "ZH", "CH", "JH"]
            .iter()
            .any(|s| Phone::parse(s) == Some(last));
        let voiceless = ["P", "T", "K", "F", "TH"]
            .iter()
            .any(|s| Phone::parse(s) == Some(last));
        let add = if sibilant {
            "IH0 Z"
        } else if voiceless {
            "S"
        } else {
            "Z"
        };
        phones.extend(arpabet(add)?);
        Some(phones)
    }
}

/// How much of a text the model says in one pass. Its working memory
/// grows with the piece: about 30 MB for each second of sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pieces {
    /// As many whole sentences as fit in [`MOST`] letters, about half a
    /// minute of sound: the fewest joins.
    Fitting,
    /// One sentence at a time, so a long text never needs more memory
    /// than its longest sentence.
    Sentence,
}

impl Pieces {
    /// What this build says in one pass: a sentence on a phone (iOS and
    /// Android), where memory is short, and as much as fits elsewhere.
    #[must_use]
    pub const fn for_this_device() -> Self {
        if cfg!(any(target_os = "ios", target_os = "android")) {
            Self::Sentence
        } else {
            Self::Fitting
        }
    }
}

/// Phoneme letters cut after every sentence (`.`, `!`, `?` or `…`, with
/// any marks and closing quotes that follow, before a space), and a
/// sentence longer than `most` characters cut again as [`split`] does.
#[must_use]
pub fn split_sentences(phonemes: &str, most: usize) -> Vec<String> {
    let letters: Vec<char> = phonemes.trim().chars().collect();
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut at = 0;
    while at < letters.len() {
        if !".!?…".contains(letters[at]) {
            at += 1;
            continue;
        }
        // The marks and closing quotes that go with this one.
        let mut end = at + 1;
        while letters.get(end).is_some_and(|c| ".!?…”\"’)".contains(*c)) {
            end += 1;
        }
        if letters.get(end).is_none_or(|c| c.is_whitespace()) {
            let sentence: String = letters[start..end].iter().collect();
            pieces.extend(split(&sentence, most));
            start = end;
        }
        at = end;
    }
    let rest: String = letters[start..].iter().collect();
    pieces.extend(split(&rest, most));
    pieces
}

/// Phoneme letters cut into pieces of at most `most` characters: at the
/// end of a sentence where one fits, else at a clause mark, else at a
/// space, else anywhere.
#[must_use]
pub fn split(phonemes: &str, most: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut rest: Vec<char> = phonemes.trim().chars().collect();
    while !rest.is_empty() {
        if rest.len() <= most {
            pieces.push(rest.iter().collect::<String>().trim().to_owned());
            break;
        }
        let window = &rest[..=most.min(rest.len() - 1)];
        let cut = [".!?…", ":;", ",—", " "]
            .iter()
            .find_map(|marks| {
                window
                    .iter()
                    .rposition(|c| marks.contains(*c))
                    .filter(|at| *at > 0)
            })
            .map_or(most, |at| at + 1)
            .min(most);
        let piece: String = rest[..cut].iter().collect();
        let piece = piece.trim();
        if !piece.is_empty() {
            pieces.push(piece.to_owned());
        }
        rest.drain(..cut);
    }
    pieces.retain(|piece| !piece.is_empty());
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dictionary of the words the tests say.
    fn lexicon() -> Lexicon {
        Lexicon::parse(
            "hello HH AH0 L OW1\nworld W ER1 L D\nthe DH AH0\nrecord R AH0 K AO1 R D\n\
             record(2) R EH1 K ER0 D\nread R EH1 D\nread(2) R IY1 D\nto T UW1\ni AY1\n\
             have HH AE1 V\nplay P L EY1\ncat K AE1 T\nbox B AA1 K S\nwe W IY1\nwill W IH1 L\n\
             dog D AO1 G\nis IH1 Z\nit IH1 T\nnot N AA1 T\nlet L EH1 T\n",
        )
    }

    fn us() -> Phonemizer {
        Phonemizer::new(lexicon(), None, Accent::American)
    }

    #[test]
    fn a_sentence_becomes_kokoros_letters() {
        assert_eq!(us().phonemes("Hello, world!"), "həlˈO, wˈɜɹld!");
        assert_eq!(us().phonemes("the world"), "ðə wˈɜɹld");
        assert_eq!(us().phonemes(""), "");
        let mut gb = us();
        gb.set_accent(Accent::British);
        assert_eq!(gb.phonemes("Hello world."), "həlˈQ wˈɜːld.");
    }

    #[test]
    fn senses_follow_the_word_before() {
        assert_eq!(us().phonemes("the record"), "ðə ɹˈɛkəɹd");
        assert_eq!(us().phonemes("to record"), "tə ɹəkˈɔɹd");
        assert_eq!(us().phonemes("I read"), "ˌI ɹˈid");
        assert_eq!(us().phonemes("I have read"), "ˌI hæv ɹˈɛd");
    }

    #[test]
    fn endings_build_on_known_words() {
        assert_eq!(us().phonemes("cats"), "kˈæts");
        assert_eq!(us().phonemes("dogs"), "dˈɔɡz");
        assert_eq!(us().phonemes("boxes"), "bˈɑksᵻz");
        assert_eq!(us().phonemes("we'll"), "wˈil");
        assert_eq!(us().phonemes("isn't"), "ˈɪzənt");
    }

    #[test]
    fn unknown_words_without_the_network_are_spelled() {
        assert_eq!(us().phonemes("zq"), "zˈi kjˈu");
        assert_eq!(us().phonemes("the FBI"), "ðə ˈɛf bˈi ˈI");
    }

    #[test]
    fn pieces_fit_and_cut_at_sentence_ends_first() {
        let text = "ab cd. ef gh, ij kl";
        assert_eq!(split(text, 100), [text]);
        assert_eq!(split(text, 10), ["ab cd.", "ef gh,", "ij kl"]);
        assert_eq!(split("abcdefghij", 4), ["abcd", "efgh", "ij"]);
        assert!(split("", 10).is_empty());
        let long = "wˈɜɹld ".repeat(200);
        assert!(split(&long, MOST).iter().all(|p| p.chars().count() <= MOST));
    }

    #[test]
    fn sentence_pieces_hold_one_sentence_each() {
        let text = "ab cd. ef gh, ij? kl!? mn… “op.” qr";
        // Everything fits one pass, and is still said a sentence at a time.
        assert_eq!(split(text, 100), [text]);
        assert_eq!(
            split_sentences(text, 100),
            ["ab cd.", "ef gh, ij?", "kl!?", "mn…", "“op.”", "qr"]
        );
        // A sentence too long for a pass is cut as before.
        assert_eq!(
            split_sentences("ab cd, ef gh. ij", 7),
            ["ab cd,", "ef gh.", "ij"]
        );
        assert!(split_sentences("", 10).is_empty());
        assert_eq!(split_sentences(" ab ", 10), ["ab"]);
        // No letter is lost or said twice.
        let joined: String = split_sentences(text, 100).join(" ");
        assert_eq!(joined, text);
        // The same words either way, through the front end.
        let said = "Hello world. The cat is not the dog! We will play.";
        let whole = us().pieces(said, Pieces::Fitting);
        let each = us().pieces(said, Pieces::Sentence);
        assert_eq!(whole.len(), 1);
        assert_eq!(each.len(), 3);
        assert_eq!(each.join(" "), whole[0]);
        assert_eq!(us().sentences(said), whole);
    }

    #[test]
    fn a_phone_says_a_sentence_a_pass_and_a_computer_what_fits() {
        let phone = cfg!(any(target_os = "ios", target_os = "android"));
        assert_eq!(
            Pieces::for_this_device() == Pieces::Sentence,
            phone,
            "{:?}",
            Pieces::for_this_device()
        );
    }
}
