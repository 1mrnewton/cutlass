//! Comparing words the way a search should.

/// Whether every word of `query` is in one of `texts`.
pub(crate) fn matches(texts: &[&str], query: &str) -> bool {
    let texts: Vec<String> = texts.iter().map(|text| fold(text)).collect();
    fold(query)
        .split_whitespace()
        .all(|word| texts.iter().any(|text| text.contains(word)))
}

/// `text` in small letters, without what people leave out when they type.
pub(crate) fn fold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for letter in text.chars() {
        for small in width(letter).to_lowercase() {
            match small {
                // Accents written apart, Arabic vowel marks and the stretch
                // letter, and invisible direction marks.
                '\u{300}'..='\u{36f}'
                | '\u{64b}'..='\u{652}'
                | '\u{640}'
                | '\u{200e}'
                | '\u{200f}'
                | '\u{2066}'..='\u{2069}' => {}
                'ß' => out.push_str("ss"),
                'æ' => out.push_str("ae"),
                'œ' => out.push_str("oe"),
                other => out.push(base(other)),
            }
        }
    }
    out
}

/// A full-width letter as the ordinary one, and katakana as hiragana.
fn width(letter: char) -> char {
    let code = u32::from(letter);
    let other = match letter {
        '\u{3000}' => 0x20,
        '\u{ff01}'..='\u{ff5e}' => code - 0xfee0,
        '\u{30a1}'..='\u{30f6}' => code - 0x60,
        _ => return letter,
    };
    char::from_u32(other).unwrap_or(letter)
}

/// The plain letter under an accent, and one form for the Arabic letters
/// that are typed for one another.
fn base(letter: char) -> char {
    match letter {
        'à'..='å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'č' => 'c',
        'ď' | 'đ' => 'd',
        'è'..='ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e',
        'ğ' => 'g',
        'ì'..='ï' | 'ī' | 'į' | 'ı' => 'i',
        'ł' => 'l',
        'ñ' | 'ń' | 'ň' => 'n',
        'ò'..='ö' | 'ø' | 'ō' | 'ő' => 'o',
        'ř' => 'r',
        'ś' | 'ş' | 'š' | 'ș' => 's',
        'ť' | 'ț' => 't',
        'ù'..='ü' | 'ū' | 'ů' | 'ű' => 'u',
        'ý' | 'ÿ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        'ё' => 'е',
        'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
        'ى' => 'ي',
        'ة' => 'ه',
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::{fold, matches};

    #[test]
    fn case_accents_and_letter_forms_make_no_difference() {
        assert_eq!(fold("Éclair Größe"), "eclair grosse");
        assert_eq!(fold("E\u{301}clair"), "eclair");
        assert_eq!(fold("Ёлка"), "елка");
        assert_eq!(fold("أَلْوَان"), fold("الوان"));
        assert_eq!(fold("Ｚｏｏｍ　ズーム"), fold("zoom ずーむ"));
        assert_eq!(fold("ग्लिच"), "ग्लिच", "Hindi vowel signs are kept");
    }

    #[test]
    fn each_word_may_be_in_either_language() {
        let texts = ["Film grain", "Filmkörnung"];
        for query in ["", "  ", "grain", "FILM", "kornung", "grain körnung", "fil"] {
            assert!(matches(&texts, query), "{query}");
        }
        assert!(!matches(&texts, "grain blur"));
    }
}
