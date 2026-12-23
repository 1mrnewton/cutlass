//! Comparing words the way a search should.

/// Whether every word of `query` is in one of `texts`.
pub(crate) fn matches(texts: &[&str], query: &str) -> bool {
    // A library that is not being searched asks this of every tile it has.
    if query.trim().is_empty() {
        return true;
    }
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
                // letter, the dot under a Hindi letter for a foreign sound,
                // and invisible marks that join, part or turn letters.
                '\u{300}'..='\u{36f}'
                | '\u{64b}'..='\u{652}'
                | '\u{670}'
                | '\u{640}'
                | '\u{93c}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2066}'..='\u{2069}' => {}
                // The marks that voice a kana letter, when they stand apart
                // from it as half-width ones always do.
                '\u{3099}' | '\u{309b}' | '\u{ff9e}' => voice(&mut out, 1),
                '\u{309a}' | '\u{309c}' | '\u{ff9f}' => voice(&mut out, 2),
                'ß' => out.push_str("ss"),
                'æ' => out.push_str("ae"),
                'œ' => out.push_str("oe"),
                other => out.push(base(other)),
            }
        }
    }
    out
}

/// The hiragana for the half-width katakana from U+FF66 on.
const HALF_WIDTH: &str = "をぁぃぅぇぉゃゅょっーあいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわん";

/// A full-width letter as the ordinary one, and katakana of either width as
/// hiragana.
fn width(letter: char) -> char {
    let code = u32::from(letter);
    let other = match letter {
        '\u{3000}' => 0x20,
        '\u{ff01}'..='\u{ff5e}' => code - 0xfee0,
        '\u{30a1}'..='\u{30f6}' => code - 0x60,
        '\u{ff66}'..='\u{ff9d}' => {
            let place = usize::try_from(code - 0xff66).unwrap_or(usize::MAX);
            return HALF_WIDTH.chars().nth(place).unwrap_or(letter);
        }
        _ => return letter,
    };
    char::from_u32(other).unwrap_or(letter)
}

/// Gives the last letter of `out` its voiced form, `step` places on: か with
/// a mark is が. A letter that has none stays, and the mark is dropped.
fn voice(out: &mut String, step: u32) {
    let Some(last) = out.chars().next_back() else {
        return;
    };
    let voiced = match (last, step) {
        ('う', 1) => Some('ゔ'),
        ('は' | 'ひ' | 'ふ' | 'へ' | 'ほ', _)
        | (
            'か' | 'き' | 'く' | 'け' | 'こ' | 'さ' | 'し' | 'す' | 'せ' | 'そ' | 'た' | 'ち'
            | 'つ' | 'て' | 'と',
            1,
        ) => char::from_u32(u32::from(last) + step),
        _ => None,
    };
    if let Some(voiced) = voiced {
        out.pop();
        out.push(voiced);
    }
}

/// The plain letter under an accent, one form for the Arabic letters that
/// are typed for one another, and the digits as 0 to 9.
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
        '\u{958}' => 'क',
        '\u{959}' => 'ख',
        '\u{95a}' => 'ग',
        '\u{95b}' => 'ज',
        '\u{95c}' => 'ड',
        '\u{95d}' => 'ढ',
        '\u{95e}' => 'फ',
        '\u{95f}' => 'य',
        '٠'..='٩' => digit(letter, '٠'),
        '०'..='९' => digit(letter, '०'),
        other => other,
    }
}

/// A digit of a script whose nought is `nought`, as 0 to 9.
fn digit(letter: char, nought: char) -> char {
    let value = u32::from(letter) - u32::from(nought);
    char::from_digit(value, 10).unwrap_or(letter)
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
        // The foreign sound of ph and z, as one letter, as two, and left out.
        assert_eq!(fold("\u{95e}िल्टर"), fold("फ\u{93c}िल्टर"));
        assert_eq!(fold("\u{95e}िल्टर"), fold("फिल्टर"));
        assert_eq!(fold("می\u{200c}شود"), fold("میشود"));
        assert_eq!(fold("٤٥ ४५"), "45 45");
    }

    #[test]
    fn half_width_kana_and_marks_apart_are_the_same_letters() {
        assert_eq!(fold("ｽﾞｰﾑ"), "ずーむ");
        assert_eq!(fold("ｸﾞﾘｯﾁ"), fold("グリッチ"));
        assert_eq!(fold("ﾌｨﾙﾀｰ ﾎﾟｯﾌﾟ"), fold("フィルター ポップ"));
        assert_eq!(fold("カ\u{3099}ハ\u{309a}"), fold("ガパ"));
        assert_eq!(fold("ヴ"), fold("ｳﾞ"));
        assert_eq!(fold("ﾞアﾞんﾟ"), "あん", "a mark on nothing is dropped");
        for (half, whole) in ('ｦ'..='ﾝ').zip(super::HALF_WIDTH.chars()) {
            assert_eq!(fold(&half.to_string()), whole.to_string());
        }
        assert_eq!(super::HALF_WIDTH.chars().count(), 56);
    }

    #[test]
    fn each_word_may_be_in_either_language() {
        let texts = ["Film grain", "Filmkörnung"];
        for query in ["", "  ", "grain", "FILM", "kornung", "grain körnung", "fil"] {
            assert!(matches(&texts, query), "{query}");
        }
        assert!(!matches(&texts, "grain blur"));
        assert!(!matches(&[], "grain"));
    }
}
