//! Finds the languages on disk. The build script and the crate's tests share
//! this file, so a test can hand it a folder of its own. `std` only.

use std::fmt::Write;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

/// One language's folder.
#[derive(Debug)]
pub(crate) struct Found {
    /// The folder's name, which is the language's tag.
    pub(crate) tag: String,
    /// Its `.ftl` files, by name.
    pub(crate) files: Vec<(String, PathBuf)>,
}

/// The language folders in `locales`, by tag. A hidden entry, a loose file,
/// a file that is not `.ftl` and a folder with no `.ftl` are passed over.
pub(crate) fn scan(locales: &Path) -> io::Result<Vec<Found>> {
    let mut found = Vec::new();
    for (tag, folder) in entries(locales)? {
        if !folder.is_dir() {
            continue;
        }
        let mut files = entries(&folder)?;
        files.retain(|(name, path)| name.ends_with(".ftl") && path.is_file());
        if !files.is_empty() {
            found.push(Found { tag, files });
        }
    }
    if !found.iter().any(|language| language.tag == "en") {
        return Err(io::Error::new(
            ErrorKind::NotFound,
            format!("no English in {}", locales.display()),
        ));
    }
    Ok(found)
}

/// What `folder` holds by name, sorted, without hidden entries.
fn entries(folder: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    let mut all = Vec::new();
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("{} is not named in Unicode", path.display()),
            ));
        };
        if !name.starts_with('.') {
            all.push((name.to_owned(), path));
        }
    }
    all.sort();
    Ok(all)
}

/// The Rust table that embeds what [`scan`] found.
pub(crate) fn embed(found: &[Found]) -> String {
    let mut code = String::from("static EMBEDDED: &[(&str, &[(&str, &str)])] = &[\n");
    // Writing to a string does not fail.
    for language in found {
        let _ = writeln!(code, "    ({:?}, &[", language.tag);
        for (name, path) in &language.files {
            let _ = writeln!(
                code,
                "        ({name:?}, include_str!({:?})),",
                path.display().to_string()
            );
        }
        code.push_str("    ]),\n");
    }
    code.push_str("];\n");
    code
}
