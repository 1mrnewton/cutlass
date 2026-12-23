//! Full paths as Windows shows them.
//!
//! [`Path::canonicalize`] gives `\\?\C:\Clips\a.mp4` on Windows. The system
//! reads and writes such a path, but Explorer and other programs may not
//! take it, and it is not a path to show or to keep in a project.

use std::path::{Path, PathBuf};

/// The full path of the file at `path`, links followed, written the usual
/// way for the system.
pub fn full_path(path: &Path) -> std::io::Result<PathBuf> {
    path.canonicalize().map(plain)
}

/// `path` without the `\\?\` Windows puts before a canonical path. Other
/// systems have none, and get `path` back.
#[must_use]
pub fn plain(path: PathBuf) -> PathBuf {
    if !cfg!(windows) {
        return path;
    }
    match path.to_str().and_then(without_prefix) {
        Some(plain) => PathBuf::from(plain),
        None => path,
    }
}

/// `text` without its `\\?\`, or `None` when it has none, or needs it: a name
/// ending in a dot or a space is only reached with it.
fn without_prefix(text: &str) -> Option<String> {
    let rest = text.strip_prefix(r"\\?\")?;
    if rest
        .split('\\')
        .any(|name| name.ends_with('.') || name.ends_with(' '))
    {
        return None;
    }
    if let Some(share) = rest.strip_prefix(r"UNC\") {
        return Some(format!(r"\\{share}"));
    }
    match rest.as_bytes() {
        [drive, b':', b'\\', ..] if drive.is_ascii_alphabetic() => Some(rest.to_owned()),
        _ => None,
    }
}

/// What Explorer is given to show a file picked in its folder. The quotes go
/// round the path alone: Explorer does not read the option inside them.
#[cfg(any(windows, test))]
pub fn explorer_select(path: &Path) -> std::ffi::OsString {
    let mut select = std::ffi::OsString::from("/select,\"");
    select.push(plain(path.to_path_buf()));
    select.push("\"");
    select
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drive_and_a_share_lose_the_prefix() {
        assert_eq!(
            without_prefix(r"\\?\C:\My Clips\a.mp4").as_deref(),
            Some(r"C:\My Clips\a.mp4")
        );
        assert_eq!(
            without_prefix(r"\\?\UNC\nas\films\a.mp4").as_deref(),
            Some(r"\\nas\films\a.mp4")
        );
    }

    #[test]
    fn a_path_that_needs_the_prefix_or_has_none_is_left() {
        for kept in [
            r"C:\Clips\a.mp4",
            r"\\nas\films\a.mp4",
            r"\\?\Volume{0f2c}\a.mp4",
            r"\\?\C:\Clips.\a.mp4",
            r"\\?\C:\Clips\a ",
            "/home/ama/a.mp4",
        ] {
            assert_eq!(without_prefix(kept), None, "{kept}");
        }
    }

    #[test]
    fn explorer_gets_the_quotes_round_the_path_alone() {
        assert_eq!(
            explorer_select(Path::new(r"C:\My Clips\a, b.mp4")),
            std::ffi::OsString::from(r#"/select,"C:\My Clips\a, b.mp4""#)
        );
    }
}
