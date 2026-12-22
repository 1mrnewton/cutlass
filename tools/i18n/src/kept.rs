//! The parts of a text that no language changes: markup, addresses, key
//! glyphs, and the names of file formats.

use std::collections::{BTreeMap, BTreeSet};

const KEY_GLYPHS: &str = "⌘⌥⇧⌃⎋⌫⌦⏎↩↵⌤⇥⇤⇪␣⇞⇟↖↘←→↑↓";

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
        return Some(first.len_utf8());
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

/// The file formats a text names.
pub(crate) fn formats(text: &str) -> BTreeSet<&'static str> {
    FORMATS
        .into_iter()
        .filter(|format| has_word(text, format))
        .collect()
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
        assert_eq!(listed("Press ⇧⌘S"), [("⇧", 1), ("⌘", 1)]);
        assert_eq!(listed("Press Ctrl+Shift+S."), [("Ctrl+Shift+S", 1)]);
        assert_eq!(listed("Shift the clip"), []);
        assert_eq!(listed(""), []);
        assert_eq!(listed("<"), []);
    }

    #[test]
    fn formats_are_whole_words() {
        assert_eq!(formats("Export GIF로 저장").into_iter().next(), Some("GIF"));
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
