//! Keeps the app's translations in `crates/i18n/locales`: finds what is
//! missing, stale or broken, hands it out as sheets, and files what comes
//! back. `crates/i18n/README.md` explains the commands.

#![forbid(unsafe_code)]

mod apart;
mod apply;
mod check;
mod code;
mod glossary;
#[cfg(test)]
mod guards;
mod judge;
mod kept;
mod literals;
mod pattern;
mod plurals;
mod pseudo;
mod sheet;
mod status;
#[cfg(test)]
mod tests;
mod tree;
mod uses;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use unic_langid::LanguageIdentifier;

use code::Code;
use literals::Change;
use pattern::BLANK;
use tree::{Locale, Tree};

const USAGE: &str = "\
cargo run -p i18n -- COMMAND

  check                          what is broken, and what is not translated
  literals [--shrink]            words written into the desktop's code. --shrink
                                 takes the ones that are gone off the lists
  literals --after-merge         also adds the new ones. Only for the job that
                                 combines branches written before the lists
  todo [--lang TAG] [--out PATH] a sheet per language of what it needs
  apply FILE...                  checks filled sheets and files them
  tidy                           takes messages and glossary terms English no
                                 longer has out of the other languages
  new-language TAG               a folder and a first sheet for a language
  status [--release]             how far each language is
  pseudo                         the stretched, accented English, to look at

Sheets go to target/i18n/todo/TAG.ftl. --out names a file with --lang, a
folder without it, and - prints the sheet.
";

/// Where the code and the words are, and where sheets go.
struct Places {
    /// The top of the repository.
    repo: PathBuf,
    locales: PathBuf,
    made: PathBuf,
}

fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().unwrap_or(root);
    let places = Places {
        locales: root.join("crates/i18n/locales"),
        made: root.join("target/i18n"),
        repo: root,
    };
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut out = String::new();
    let result = run(&arguments, &places, &mut out);
    // A closed pipe, as from `| head`, is the reader's choice.
    let _ = io::stdout().write_all(out.as_bytes());
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            let _ = writeln!(io::stderr(), "i18n: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs one command and says whether all was well.
fn run(arguments: &[String], places: &Places, out: &mut String) -> Result<bool, String> {
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let Some((command, rest)) = arguments.split_first() else {
        return Err(format!("say what to do\n\n{USAGE}"));
    };
    match (*command, rest) {
        ("check", []) => run_check(places, out),
        ("literals", []) => run_literals(None, places, out),
        ("literals", ["--shrink"]) => run_literals(Some(Change::Shrink), places, out),
        ("literals", ["--after-merge"]) => run_literals(Some(Change::AddAll), places, out),
        ("todo", rest) => run_todo(rest, places, out),
        ("apply", files) if !files.is_empty() => run_apply(files, places, out),
        ("tidy", []) => {
            let dropped = apply::tidy(&places.locales)?;
            for apply::Tidied {
                tag,
                messages,
                terms,
            } in &dropped
            {
                for (what, gone) in [("dropped", messages), ("glossary terms dropped", terms)] {
                    if !gone.is_empty() {
                        let (count, gone) = (gone.len(), gone.join(", "));
                        out.push_str(&format!("{tag}: {count} {what}: {gone}\n"));
                    }
                }
            }
            if dropped.is_empty() {
                out.push_str("nothing to drop\n");
            }
            Ok(true)
        }
        ("new-language", [tag]) => run_new(tag, places, out),
        ("status", rest @ ([] | ["--release"])) => {
            let tree = Tree::open(&places.locales)?;
            out.push_str(&status::status(&tree, !rest.is_empty()));
            Ok(true)
        }
        ("pseudo", []) => run_pseudo(places, out),
        ("help" | "--help" | "-h", _) => {
            out.push_str(USAGE);
            Ok(true)
        }
        _ => Err(format!("cannot do \"{}\"\n\n{USAGE}", arguments.join(" "))),
    }
}

fn run_check(places: &Places, out: &mut String) -> Result<bool, String> {
    let tree = Tree::open(&places.locales)?;
    let code = Code::open(&places.repo)?;
    let mut report = check::check(&tree);
    report.errors.extend(uses::check(&tree, &code));
    let written = literals::check(&code, &literals::Lists::open(&places.literals())?);
    for warning in &report.warnings {
        out.push_str(&format!("warning: {warning}\n"));
    }
    for error in &report.errors {
        out.push_str(&format!("error: {error}\n"));
    }
    for error in &written {
        out.push_str(&format!("error: {error}\n"));
    }
    out.push_str(&format!(
        "{} messages in {} languages: {} errors, {} warnings\n",
        tree.wanted().count(),
        tree.others.len() + 1,
        report.errors.len() + written.len(),
        report.warnings.len()
    ));
    Ok(report.errors.is_empty() && written.is_empty())
}

fn run_literals(change: Option<Change>, places: &Places, out: &mut String) -> Result<bool, String> {
    let code = Code::open(&places.repo)?;
    let mut lists = literals::Lists::open(&places.literals())?;
    if let Some(change) = change {
        let (added, removed) = lists.update(&code, change)?;
        out.push_str(&format!("{added} added to the lists, {removed} removed\n"));
    }
    let errors = literals::check(&code, &lists);
    for error in &errors {
        out.push_str(&format!("error: {error}\n"));
    }
    out.push_str(&format!(
        "{} literals to move in {} files: {} errors\n",
        lists.count(),
        lists.files(),
        errors.len()
    ));
    Ok(errors.is_empty())
}

fn run_todo(options: &[&str], places: &Places, out: &mut String) -> Result<bool, String> {
    let (mut tag, mut to) = (None, None);
    let mut rest = options.iter();
    while let Some(option) = rest.next() {
        let place = match *option {
            "--lang" => &mut tag,
            "--out" => &mut to,
            other => return Err(format!("todo does not take {other}\n\n{USAGE}")),
        };
        let value = rest
            .next()
            .ok_or_else(|| format!("{option} needs a value"))?;
        *place = Some(*value);
    }
    let tree = Tree::open(&places.locales)?;
    let wanted: Vec<&Locale> = match tag {
        Some(tag) => vec![tree.locale(tag).ok_or_else(|| {
            format!("there is no language {tag}: start it with new-language {tag}")
        })?],
        None => tree.others.iter().collect(),
    };
    if to == Some("-") && tag.is_none() {
        return Err("--out - prints one sheet: say which with --lang".to_owned());
    }
    let mut failed = false;
    for locale in wanted {
        let Some(sheet) = sheet::sheet(&tree, locale)? else {
            if to != Some("-") {
                let old = places.sheet(&locale.tag);
                // An old sheet would only bring old words back.
                if to.is_none() && sheet::keep_work(&tree, locale, &old).is_ok() {
                    let _ = fs::remove_file(old);
                }
                out.push_str(&format!("{}: nothing to do\n", locale.tag));
            }
            continue;
        };
        let file = match (to, tag) {
            (Some("-"), _) => {
                out.push_str(&sheet.text);
                continue;
            }
            (Some(file), Some(_)) => PathBuf::from(file),
            (Some(folder), None) => Path::new(folder).join(format!("{}.ftl", locale.tag)),
            (None, _) => places.sheet(&locale.tag),
        };
        match sheet::write(&tree, locale, &sheet, &file) {
            Ok(()) => out.push_str(&format!(
                "{}: {} to translate in {}\n",
                locale.tag,
                sheet.count,
                file.display()
            )),
            Err(error) => {
                failed = true;
                out.push_str(&format!("{}: {error}\n", locale.tag));
            }
        }
    }
    Ok(!failed)
}

fn run_apply(files: &[&str], places: &Places, out: &mut String) -> Result<bool, String> {
    let mut well = true;
    for file in files {
        match apply::apply(&places.locales, Path::new(file)) {
            Ok(Ok(applied)) => {
                out.push_str(&format!(
                    "{file}: {} {} written, {} already there, {} left blank\n",
                    applied.tag, applied.written, applied.same, applied.blank
                ));
                if !applied.outdated.is_empty() {
                    out.push_str(&format!(
                        "  not written, as the English has changed since the sheet was made \
                         (ask for a new one): {}\n",
                        applied.outdated.join(", ")
                    ));
                }
                if !applied.dropped.is_empty() {
                    out.push_str(&format!(
                        "  dropped, as English no longer has them: {}\n",
                        applied.dropped.join(", ")
                    ));
                }
            }
            Ok(Err(faults)) => {
                well = false;
                for fault in &faults {
                    out.push_str(&format!(
                        "{file}:{}: {} {}\n",
                        fault.line, fault.id, fault.what
                    ));
                }
                out.push_str(&format!(
                    "{file}: refused, nothing written: {} to put right\n",
                    faults.len()
                ));
            }
            Err(error) => {
                well = false;
                out.push_str(&format!("{file}: refused, nothing written: {error}\n"));
            }
        }
    }
    Ok(well)
}

fn run_new(tag: &str, places: &Places, out: &mut String) -> Result<bool, String> {
    let id: LanguageIdentifier = tag
        .parse()
        .map_err(|_| format!("{tag} is not a language tag, such as sw or pt-PT"))?;
    let proper = id.to_string();
    if proper != tag {
        return Err(format!("write the tag as {proper}"));
    }
    let tree = Tree::open(&places.locales)?;
    if id.language.is_empty() || tag == "en" || tree.locale(tag).is_some() {
        return Err(format!("there is a {tag} already: use todo --lang {tag}"));
    }
    let folder = places.locales.join(tag);
    let file = places.sheet(tag);
    if file.exists() {
        return Err(format!(
            "{} is in the way: move or delete it",
            file.display()
        ));
    }
    fs::create_dir(&folder).map_err(|error| format!("{}: {error}", folder.display()))?;
    let terms = &tree.english.glossary.terms;
    if !terms.is_empty() {
        let mut glossary = String::from(
            "# The word this language uses for each editing term. The sheet asks\n\
             # for them and fills them in here.\n",
        );
        for (term, meaning) in terms {
            glossary.push_str(&format!("\n# {meaning}\n{term} = {BLANK}\n"));
        }
        let path = folder.join("glossary.txt");
        fs::write(&path, glossary).map_err(|error| format!("{}: {error}", path.display()))?;
        out.push_str(&format!("Its glossary: {}\n", path.display()));
    }
    let tree = Tree::open(&places.locales)?;
    let locale = tree
        .locale(tag)
        .ok_or_else(|| format!("{} is gone", folder.display()))?;
    if let Some(sheet) = sheet::sheet(&tree, locale)? {
        sheet::write(&tree, locale, &sheet, &file)?;
        out.push_str(&format!(
            "{} to translate in {}\nThen: cargo run -p i18n -- apply {}\n",
            sheet.count,
            file.display(),
            file.display()
        ));
    }
    Ok(true)
}

fn run_pseudo(places: &Places, out: &mut String) -> Result<bool, String> {
    let tree = Tree::open(&places.locales)?;
    let folder = places.made.join("pseudo");
    let fail = |path: &Path, error: io::Error| format!("{}: {error}", path.display());
    fs::create_dir_all(&folder).map_err(|error| fail(&folder, error))?;
    let files = pseudo::pseudo(&tree);
    for (name, text) in &files {
        let path = folder.join(name);
        fs::write(&path, text).map_err(|error| fail(&path, error))?;
    }
    out.push_str(&format!("{} files in {}\n", files.len(), folder.display()));
    Ok(true)
}

impl Places {
    /// The lists of words that are still written into the code.
    fn literals(&self) -> PathBuf {
        self.repo.join("tools/i18n/literals")
    }

    /// Where the sheet for a language goes.
    fn sheet(&self, tag: &str) -> PathBuf {
        self.made.join("todo").join(format!("{tag}.ftl"))
    }
}
