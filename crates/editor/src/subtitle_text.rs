//! The words of a subtitle file, whichever way its letters were stored.

/// What the bytes 0x80 to 0x9F are in Windows-1252; its other bytes are
/// Latin-1's, which are Unicode's own first 256. The five it leaves open
/// stay control characters, as browsers read them.
const WINDOWS_1252: [char; 32] = [
    '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}',
    '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
];

/// The text in the `bytes` of an SRT or LRC file, without a byte order
/// mark: UTF-8, UTF-16 with or without a mark, and otherwise Windows-1252,
/// which older Windows tools save in western Europe and the Americas.
/// Nothing in a file names another code page, so one from elsewhere, such
/// as a Cyrillic one, comes out in the wrong letters.
#[must_use]
pub fn subtitle_text(bytes: &[u8]) -> String {
    let wide = |bytes: &[u8], unit: fn([u8; 2]) -> u16| {
        let (pairs, _) = bytes.as_chunks::<2>();
        let units: Vec<u16> = pairs.iter().map(|pair| unit(*pair)).collect();
        String::from_utf16_lossy(&units)
    };
    match bytes {
        [0xef, 0xbb, 0xbf, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0xff, 0xfe, rest @ ..] => wide(rest, u16::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => wide(rest, u16::from_be_bytes),
        // Both kinds of file start with a digit, a bracket or a line break.
        [1..=0xff, 0, ..] => wide(bytes, u16::from_le_bytes),
        [0, 1..=0xff, ..] => wide(bytes, u16::from_be_bytes),
        _ => match std::str::from_utf8(bytes) {
            Ok(text) => text.to_owned(),
            Err(_) => bytes.iter().map(|&byte| letter(byte)).collect(),
        },
    }
}

fn letter(byte: u8) -> char {
    byte.checked_sub(0x80)
        .and_then(|at| WINDOWS_1252.get(usize::from(at)).copied())
        .unwrap_or(char::from(byte))
}

#[cfg(test)]
mod tests {
    use super::subtitle_text;

    const SRT: &str = "1\r\n00:00:00,000 --> 00:00:01,000\r\nCafé déjà vu\r\n";

    fn wide(text: &str, unit: fn(u16) -> [u8; 2]) -> Vec<u8> {
        text.encode_utf16().flat_map(unit).collect()
    }

    #[test]
    fn each_way_a_file_is_saved_reads_the_same() {
        let marked = format!("\u{feff}{SRT}");
        let latin: Vec<u8> = SRT.chars().map(|c| u8::try_from(c).unwrap()).collect();
        for bytes in [
            SRT.as_bytes().to_vec(),
            marked.as_bytes().to_vec(),
            latin,
            wide(&marked, u16::to_le_bytes),
            wide(&marked, u16::to_be_bytes),
            wide(SRT, u16::to_le_bytes),
            wide(SRT, u16::to_be_bytes),
        ] {
            assert_eq!(subtitle_text(&bytes), SRT, "{:02x?}", &bytes[..4]);
        }
    }

    #[test]
    fn windows_quotes_dashes_and_the_euro_keep_their_letters() {
        assert_eq!(
            subtitle_text(b"1\n\x93It\x92s \x805\x94 \x97 \xfcber"),
            "1\n“It’s €5” — über"
        );
    }

    #[test]
    fn letters_outside_the_first_plane_and_every_script_stay_in_unicode() {
        let text = "[00:01]Привет 日本 🎬";
        assert_eq!(subtitle_text(text.as_bytes()), text);
        assert_eq!(subtitle_text(&wide(text, u16::to_le_bytes)), text);
    }

    #[test]
    fn a_short_or_broken_file_is_read_as_far_as_it_goes() {
        for bytes in [
            &b""[..],
            b"1",
            b"\x00",
            b"\xff",
            b"\xff\xfe",
            b"\xff\xfe1",
            b"\x00\x00",
        ] {
            assert!(subtitle_text(bytes).chars().count() <= 2, "{bytes:?}");
        }
        // Marked as UTF-8 with one byte lost: the rest keeps its letters.
        assert_eq!(
            subtitle_text(b"\xef\xbb\xbf\xc3 caf\xc3\xa9"),
            "\u{fffd} café"
        );
        // Half of a pair at the end.
        assert_eq!(subtitle_text(b"\xff\xfe1\x00\x3d\xd8"), "1\u{fffd}");
    }
}
