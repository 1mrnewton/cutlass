//! Embeds every `locales/<tag>/<area>.ftl`, so a new language is a new
//! folder and a new area is a new file, with no list to keep.

#[path = "build/scan.rs"]
mod scan;

use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let locales = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?).join("locales");
    // Cargo looks through a folder named here, so a new file or folder is seen.
    writeln!(io::stdout(), "cargo::rerun-if-changed=locales")?;
    writeln!(io::stdout(), "cargo::rerun-if-changed=build")?;
    let code = scan::embed(&scan::scan(&locales)?);
    fs::write(PathBuf::from(env::var("OUT_DIR")?).join("locales.rs"), code)?;
    Ok(())
}
