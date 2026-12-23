//! The files beside a `.gltf`. An address in the file is untrusted: it may
//! only name a file in the folder the `.gltf` is in, or in a folder inside
//! that one.

use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

use crate::limits::{Cap, Limits};
use crate::{GlbError, json};

/// Letters of an address shown in a message.
const SHOWN: usize = 128;

/// The path an address names, from the folder of the file it is in. Refused
/// unless it goes down from there: an address with a scheme or a drive, one
/// from the root, one with `..`, and any of these percent-encoded.
pub(crate) fn relative(address: &str) -> Result<PathBuf, GlbError> {
    let outside = || GlbError::Outside(shown(address));
    let name = decoded(address).unwrap_or_else(|| address.to_owned());
    // An encoded mark that parts folders is not part of any name an exporter
    // writes, and hides where the path goes.
    let marks = |text: &str| text.matches(['/', '\\']).count();
    if marks(&name) != marks(address) || name.contains([':', '\0']) {
        return Err(outside());
    }
    // Some exporters on Windows write its own mark.
    let name = name.replace('\\', "/");
    if name.starts_with('/') {
        return Err(outside());
    }
    let mut path = PathBuf::new();
    for part in name.split('/') {
        match part {
            "" | "." => {}
            ".." => return Err(outside()),
            part => path.push(part),
        }
    }
    if path.as_os_str().is_empty() {
        return Err(GlbError::Field("uri"));
    }
    Ok(path)
}

/// `address` with its percent-encoded bytes put back, or `None` when it is
/// not encoded as it should be: some exporters write names as they are.
fn decoded(address: &str) -> Option<String> {
    let mut out = Vec::with_capacity(address.len());
    let mut rest = address.as_bytes();
    while let [first, after @ ..] = rest {
        if *first == b'%' {
            let digits = str::from_utf8(after.get(..2)?).ok()?;
            if !digits.bytes().all(|digit| digit.is_ascii_hexdigit()) {
                return None;
            }
            out.push(u8::from_str_radix(digits, 16).ok()?);
            rest = &after[2..];
        } else {
            out.push(*first);
            rest = after;
        }
    }
    String::from_utf8(out).ok()
}

/// The bytes of the file `address` names, `path` being what [`relative`]
/// made of it. No more than `left` bytes are read. Links are followed only
/// as long as they stay in `folder`.
pub(crate) fn read(
    folder: &Path,
    address: &str,
    path: &Path,
    left: usize,
    limits: &Limits,
) -> Result<Vec<u8>, GlbError> {
    let failed = |error: std::io::Error| match error.kind() {
        ErrorKind::NotFound => GlbError::Missing(shown(address)),
        _ => GlbError::Unreadable(shown(address), error.to_string()),
    };
    let folder = folder.canonicalize().map_err(failed)?;
    let file = folder.join(path).canonicalize().map_err(failed)?;
    if !file.starts_with(&folder) {
        return Err(GlbError::Outside(shown(address)));
    }
    read_file(&file, address, left, limits)
}

/// The bytes of the file at `path`, called `name` in messages, when there
/// are no more than `left`.
pub(crate) fn read_file(
    path: &Path,
    name: &str,
    left: usize,
    limits: &Limits,
) -> Result<Vec<u8>, GlbError> {
    let failed = |error: std::io::Error| {
        let reason = match error.kind() {
            ErrorKind::NotFound => "it is not there".to_owned(),
            _ => error.to_string(),
        };
        GlbError::Unreadable(shown(name), reason)
    };
    // Asked before it is opened: opening a pipe waits for its other end.
    let metadata = path.metadata().map_err(failed)?;
    if !metadata.is_file() {
        return Err(GlbError::Unreadable(
            shown(name),
            "it is not a file".to_owned(),
        ));
    }
    let too_large = || GlbError::Limit(Cap::FileBytes, limits.file_bytes as u64);
    let length = usize::try_from(metadata.len()).map_err(|_| too_large())?;
    if length > left {
        return Err(too_large());
    }
    let mut out = Vec::with_capacity(length);
    // It may have grown since.
    let most = (left as u64).saturating_add(1);
    let file = File::open(path).map_err(failed)?;
    file.take(most).read_to_end(&mut out).map_err(failed)?;
    if out.len() > left {
        return Err(too_large());
    }
    Ok(out)
}

fn shown(address: &str) -> String {
    json::shown(address, SHOWN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_names_a_file_at_or_below_its_folder() {
        for (address, path) in [
            ("a.bin", "a.bin"),
            ("./a.bin", "a.bin"),
            ("textures/a.png", "textures/a.png"),
            ("textures//./a.png", "textures/a.png"),
            ("textures\\a.png", "textures/a.png"),
            ("my%20texture.png", "my texture.png"),
            ("n%C3%A9.png", "né.png"),
            ("né.png", "né.png"),
            ("..a/b..png", "..a/b..png"),
            // Not encoded as it should be, so taken as it is.
            ("100%.png", "100%.png"),
            ("%zz%+1.png", "%zz%+1.png"),
            ("%ff.png", "%ff.png"),
            // Decoded once only.
            ("%252e%252e/a.png", "%2e%2e/a.png"),
        ] {
            assert_eq!(relative(address), Ok(PathBuf::from(path)), "{address}");
        }
    }

    #[test]
    fn an_address_that_leaves_its_folder_is_refused_by_name() {
        for address in [
            "../a.bin",
            "a/../../b.bin",
            "a/../b.bin",
            "..",
            "%2e%2e/a.bin",
            ".%2E/a.bin",
            "..\\a.bin",
            "%2e%2e%5ca.bin",
            "a%2f..%2f..%2Fb.bin",
            "a%2fb.bin",
            "a%5Cb.bin",
            "/etc/passwd",
            "//host/share",
            "\\\\host\\share",
            "%2Fetc/passwd",
            "C:\\a.bin",
            "C:a.bin",
            "a/C:b.bin",
            "file:///etc/passwd",
            "file%3A///etc/passwd",
            "http://x.test/a.bin",
            "HTTPS://x.test/a.bin",
            "a.bin%00.png",
        ] {
            assert_eq!(
                relative(address),
                Err(GlbError::Outside(address.to_owned())),
                "{address}"
            );
        }
        for address in ["", ".", "./"] {
            assert_eq!(relative(address), Err(GlbError::Field("uri")));
        }
    }

    #[test]
    fn a_long_address_is_cut_in_the_message() {
        let address = format!("../{}\u{7}", "a".repeat(5_000));
        let Err(GlbError::Outside(shown)) = relative(&address) else {
            panic!("refused");
        };
        assert_eq!(shown.len(), SHOWN);
    }
}
