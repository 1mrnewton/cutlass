//! How far each language is, as a table.

use std::fmt::Write;

use crate::tree::{Entry, Tree};

/// The table, and for the release notes also the ids behind its numbers.
pub(crate) fn status(tree: &Tree, release: bool) -> String {
    let mut table = String::from(
        "| Language | Tag | Translated | Missing | Stale | Unused |\n\
         | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut lists = String::new();
    let mut whole = 0;
    // Writing to a string does not fail.
    for locale in &tree.others {
        let standing = tree.standing(locale);
        let (missing, stale) = (standing.missing.len(), standing.stale.len());
        let _ = writeln!(
            table,
            "| {} | {} | {} of {} | {missing} | {stale} | {} |",
            locale.name(),
            locale.tag,
            standing.current.len(),
            standing.total,
            standing.unused.len()
        );
        if missing + stale == 0 {
            whole += 1;
            continue;
        }
        let _ = writeln!(lists, "\n### {} ({})\n", locale.name(), locale.tag);
        let stale: Vec<&Entry> = standing.stale.iter().map(|pair| pair.entry).collect();
        for (what, entries) in [
            ("Missing, shown in English", standing.missing),
            ("Stale, shown as they were", stale),
        ] {
            if !entries.is_empty() {
                let ids: Vec<String> = entries
                    .iter()
                    .map(|entry| format!("`{}`", entry.id()))
                    .collect();
                let _ = writeln!(lists, "- {what}: {}", ids.join(", "));
            }
        }
    }
    let count = tree.others.len();
    if release {
        format!("## Translations\n\n{whole} of {count} languages are complete.\n\n{table}{lists}")
    } else {
        format!("{table}\n{whole} of {count} languages are complete.\n")
    }
}
