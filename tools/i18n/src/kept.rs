//! The parts of a text that no language changes: markup, addresses, key
//! glyphs, and the names of file formats.

use std::collections::{BTreeMap, BTreeSet};

const KEY_GLYPHS: &str = "⌘⌥⇧⌃⎋⌫⌦⏎↩↵⌤⇥⇤⇪␣⇞⇟↖↘←→↑↓";

/// Those held down with another key.
const HELD: &str = "⌘⌥⇧⌃";

const MODIFIERS: [&str; 9] = [
    "Ctrl", "Control", "Cmd", "Command", "Alt", "Option", "Shift", "Super", "Win",
];

const FORMATS: [&str; 27] = [
    "MP4", "MOV", "MKV", "WebM", "AVI", "GIF", "PNG", "JPEG", "JPG", "HEIC", "WebP", "SVG", "MP3",
    "M4A", "WAV", "AAC", "FLAC", "ALAC", "H.264", "H.265", "HEVC", "AV1", "VP9", "ProRes", "SRT",
    "ASS", "VTT",
];

/// How often each piece of markup, address, key glyph and shortcut occurs.
pub(crate) fn marks(text: &str) -> BTreeMap<&str, usize> {
    let mut found = BTreeMap::new();
    let mut at = 0;
    let mut before = None;
    while let Some(letter) = text[at..].chars().next() {
        let rest = &text[at..];
        let length = mark(rest, before).unwrap_or(0);
        if length > 0 {
            *found.entry(&rest[..length]).or_insert(0) += 1;
        }
        let step = length.max(letter.len_utf8());
        before = text[at..at + step].chars().next_back();
        at += step;
    }
    found
}

/// The length of the mark that `rest` starts with.
fn mark(rest: &str, before: Option<char>) -> Option<usize> {
    let first = rest.chars().next()?;
    if KEY_GLYPHS.contains(first) {
        return Some(if HELD.contains(first) {
            shortcut(rest)
        } else {
            first.len_utf8()
        });
    }
    match first {
        '<' => {
            let end = rest.find('>')?;
            let inside = &rest[1..end];
            let named = inside.trim_start_matches('/');
            let tag = named.starts_with(|c: char| c.is_ascii_alphabetic());
            return (tag && !inside.contains('<')).then_some(end + 1);
        }
        '`' => return Some(1),
        '*' if rest.starts_with("**") => return Some(2),
        ']' if rest.starts_with("](") => return rest.find(')').map(|end| end + 1),
        _ => {}
    }
    if before.is_some_and(|before| before.is_ascii_alphanumeric()) {
        return None;
    }
    if rest.starts_with("https://") || rest.starts_with("http://") {
        let end = rest
            .find(|c: char| !c.is_ascii_graphic() || "()<>\"".contains(c))
            .unwrap_or(rest.len());
        return Some(
            rest[..end]
                .trim_end_matches(['.', ',', ';', ':', '!', '?'])
                .len(),
        );
    }
    let word = rest
        .find(|c: char| !c.is_ascii_alphanumeric())
        .unwrap_or(rest.len());
    if MODIFIERS.contains(&&rest[..word]) && rest[word..].starts_with('+') {
        let end = rest
            .find(|c: char| !c.is_ascii_graphic() || "(),.;:".contains(c))
            .unwrap_or(rest.len());
        return Some(end);
    }
    None
}

/// The length of the shortcut that `rest` starts with: glyphs of keys held
/// down, then the key pressed with them, as in `⇧⌘S`, `⌘+S`, `⌥F4` or `⌘[`.
/// A longer word is no key but the text's own, as in `⌘-click`, and a comma or
/// a full stop may end a clause.
fn shortcut(rest: &str) -> usize {
    let glyphs = rest
        .find(|c: char| !KEY_GLYPHS.contains(c))
        .unwrap_or(rest.len());
    let after = &rest[glyphs..];
    let key = |text: &str| -> Option<usize> {
        let length = text
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(text.len());
        let word = &text[..length];
        let numbered = word.strip_prefix(['F', 'f']).is_some_and(|number| {
            (1..=2).contains(&number.len()) && number.bytes().all(|digit| digit.is_ascii_digit())
        });
        // An accented letter goes on with the word.
        let ends = !text[length..].starts_with(|c: char| c.is_alphabetic() && c < '\u{250}');
        ((length == 1 && ends) || numbered).then_some(length)
    };
    let joined = after
        .strip_prefix(['+', '-'])
        .and_then(key)
        .map(|length| length + 1);
    let sign = || {
        let one = after.starts_with(|c: char| "+-=[]/\\'".contains(c));
        let alone = !after[usize::from(one)..].starts_with(char::is_alphanumeric);
        (one && alone).then_some(1)
    };
    glyphs + key(after).or(joined).or_else(sign).unwrap_or(0)
}

/// The file formats a text names, in capitals or not, and the endings of
/// files, such as `.cube`.
pub(crate) fn formats(text: &str) -> BTreeSet<String> {
    let named = FORMATS
        .into_iter()
        .flat_map(|format| [format.to_owned(), format.to_lowercase()])
        .filter(|format| has_word(text, format));
    named.chain(endings(text).map(str::to_owned)).collect()
}

/// Each other file ending that stands by itself, as in "a .cube file". In a
/// name, such as `clip.cube`, the dot may be any dot.
fn endings(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices('.').filter_map(|(at, _)| {
        let before = text[..at].chars().next_back();
        if before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '.') {
            return None;
        }
        let rest = &text[at + 1..];
        let length = rest
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(rest.len());
        let word = &rest[..length];
        let is_ending =
            (2..=8).contains(&length) && word.contains(|c: char| c.is_ascii_alphabetic());
        let known = FORMATS.iter().any(|one| one.eq_ignore_ascii_case(word));
        (is_ending && !known).then(|| &text[at..=at + length])
    })
}

/// Whether `word` is in `text` with no Latin letter or digit against it.
/// Other letters may touch it, as in Korean "GIF로".
fn has_word(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = text[at + word.len()..].chars().next();
        ![before, after]
            .into_iter()
            .flatten()
            .any(|c| c.is_ascii_alphanumeric())
    })
}

/// The first character that is invisible and does not belong in a label:
/// controls, and marks that turn text around or hide in it. The joiners of
/// Hindi and the single direction marks of Arabic are allowed.
pub(crate) fn hidden(text: &str) -> Option<char> {
    text.chars().find(|&c| {
        (c.is_control() && c != '\n')
            || matches!(c,
                '\u{ad}' | '\u{200b}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}'
                | '\u{feff}' | '\u{fff9}'..='\u{fffc}')
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{formats, hidden, marks};

    fn listed(text: &str) -> Vec<(&str, usize)> {
        marks(text).into_iter().collect()
    }

    #[test]
    fn marks_are_found_in_running_text() {
        assert_eq!(listed("Save the clip, 3 < 4 * 5"), []);
        assert_eq!(listed("<b>Now</b>"), [("</b>", 1), ("<b>", 1)]);
        assert_eq!(listed("**Now** `x`"), [("**", 2), ("`", 2)]);
        assert_eq!(
            listed("See [this](https://a.b/c)."),
            [("](https://a.b/c)", 1)]
        );
        assert_eq!(listed("在https://a.b/c。好"), [("https://a.b/c", 1)]);
        assert_eq!(listed("Go to https://a.b/c."), [("https://a.b/c", 1)]);
        assert_eq!(listed("Press ⇧⌘S"), [("⇧⌘S", 1)]);
        assert_eq!(listed("Press Ctrl+Shift+S."), [("Ctrl+Shift+S", 1)]);
        assert_eq!(listed("Shift the clip"), []);
        // A key with those held down is one mark, a word after them is not.
        for (text, mark) in [
            ("(⌘E)", "⌘E"),
            ("⌘S로 저장", "⌘S"),
            ("按⌘S保存", "⌘S"),
            ("⌥F4.", "⌥F4"),
            ("⌘+S", "⌘+S"),
            ("⌘-S", "⌘-S"),
            ("⌘⌫", "⌘⌫"),
            ("⌘[ goes back", "⌘["),
            ("⌘+ and more", "⌘+"),
            ("Hold ⌘, then drag", "⌘"),
            ("⌘-click", "⌘"),
            ("⌘-Klick", "⌘"),
            ("⌘+Klick", "⌘"),
            ("⌘ a", "⌘"),
            ("⌘été", "⌘"),
            ("(⌘)", "⌘"),
            ("⌘", "⌘"),
        ] {
            assert_eq!(listed(text), [(mark, 1)], "{text}");
        }
        assert_eq!(listed(""), []);
        assert_eq!(listed("<"), []);
    }

    #[test]
    fn formats_are_whole_words() {
        let listed = |text: &str| formats(text).into_iter().collect::<Vec<_>>();
        assert_eq!(listed("Export GIF로 저장"), ["GIF"]);
        assert_eq!(listed("Save as .mp4 or .cube."), [".cube", "mp4"]);
        assert_eq!(listed("clip.mov"), ["mov"]);
        assert_eq!(listed("파일.cube로"), [".cube"]);
        assert!(listed("Wait... and .5 or cutlass.sh. Then").is_empty());
        assert!(formats("A MOVIE, some GIFs").is_empty());
        assert_eq!(formats("H.264-Datei").len(), 1);
    }

    #[test]
    fn invisible_characters_are_told_from_joiners() {
        assert_eq!(hidden("a\u{200d}b\u{200c}\u{200f}\n"), None);
        for bad in [
            '\u{7}', '\t', '\r', '\u{202e}', '\u{2068}', '\u{feff}', '\u{200b}',
        ] {
            assert_eq!(hidden(&format!("a{bad}b")), Some(bad));
        }
    }
}
