//! File names every system takes. A template made on a Mac or on Linux is
//! passed on to Windows, which refuses some names those two allow and reads
//! others as something else: `a:b` is a hidden stream of the file `a`, and
//! `NUL.mp4` is a device.
//! <https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file>

/// Whether `c` may stand in a file name on every system.
fn fits(c: char) -> bool {
    !matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') && !c.is_control()
}

/// Whether Windows reads `name` as a device, whatever its extension.
fn device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end();
    let upper = stem.to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    upper
        .strip_prefix("COM")
        .or_else(|| upper.strip_prefix("LPT"))
        .is_some_and(|port| {
            let mut port = port.chars();
            matches!(port.next(), Some('1'..='9' | '¹' | '²' | '³')) && port.next().is_none()
        })
}

/// Whether one file or folder name means the same file on every system.
pub(crate) fn portable(name: &str) -> bool {
    !name.is_empty() && name.chars().all(fits) && !name.ends_with(['.', ' ']) && !device(name)
}

/// `name` with what some system refuses changed: a dash for each character,
/// nothing for dots and spaces at the end, and a dash after a device's
/// name. It is empty when nothing is left. A portable name stays as it is.
pub(crate) fn made_portable(name: &str) -> String {
    let name: String = name
        .chars()
        .map(|c| if fits(c) { c } else { '-' })
        .collect();
    let name = name.trim_end_matches(['.', ' ']);
    if device(name) {
        let at = name.find('.').unwrap_or(name.len());
        let (stem, rest) = name.split_at(at);
        return format!("{}-{rest}", stem.trim_end());
    }
    name.to_owned()
}

#[cfg(test)]
mod tests {
    use super::{made_portable, portable};

    #[test]
    fn a_name_windows_takes_stays_as_it_is() {
        for name in [
            "clip.mp4",
            "Ünï çlip 2.mov",
            ".temp",
            "a.b.c",
            "Console.mp4",
            "COM10",
            "COM",
            "null.txt",
        ] {
            assert!(portable(name), "{name}");
            assert_eq!(made_portable(name), name);
        }
    }

    #[test]
    fn a_name_windows_refuses_or_reads_as_something_else_is_changed() {
        for (name, made) in [
            ("What?.mp4", "What-.mp4"),
            ("a:b.mp4", "a-b.mp4"),
            ("C:clip.mp4", "C-clip.mp4"),
            ("line\nbreak", "line-break"),
            ("the end...", "the end"),
            ("space ", "space"),
            ("NUL", "NUL-"),
            ("nul.tar.gz", "nul-.tar.gz"),
            ("Con .mp4", "Con-.mp4"),
            ("com1.mp4", "com1-.mp4"),
            ("LPT³", "LPT³-"),
        ] {
            assert!(!portable(name), "{name}");
            assert_eq!(made_portable(name), made);
            assert!(portable(made), "{made}");
        }
        assert_eq!(made_portable("..."), "");
        assert!(!portable(""));
    }
}
