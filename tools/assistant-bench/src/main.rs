//! Scores a model on real editing asks, through the assistant's own loop.
//!
//! Each case is a project, an ask a user would type, and a check of the
//! draft the turn leaves. The turn runs as the desktop runs one: the same
//! system prompt, settings context and tool list, the same registry,
//! skills, catalog and sandbox, the view note after the ask, and a helper
//! for look-ups. What the window would do with media is stood in for
//! (`host.rs`): a probe answers from a table, speech returns fixed words,
//! and no frame is drawn.
//!
//! The model is one served on this machine over the chat completions
//! protocol, as Settings › Assistant reaches it: Ollama, llama.cpp's
//! server or LM Studio.
//!
//! ```text
//! cargo run --release -p assistant-bench -- --model qwen2.5:7b --runs 3
//! cargo run --release -p assistant-bench -- --list
//! ```
//!
//! `--runs N` asks each case N times, since a model does not answer the
//! same way twice. `--json <path>` writes every run; `--transcripts <dir>`
//! writes each turn as the model saw it. It exits 1 when a run failed.

#![forbid(unsafe_code)]

mod cases;
mod fixture;
mod host;
mod look;
mod run;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use cutlass_agent::{ChatModel, LocalModel, LoopbackHttp};
use cutlass_settings::{DEFAULT_LOCAL_NAME, DEFAULT_LOCAL_URL, DEFAULT_STEP_CAP, Settings};
use serde_json::{Value, json};

use crate::cases::{Case, Level, cases};
use crate::run::{Ran, run_case};

/// A result line on stdout. A closed pipe is not an error worth stopping for.
macro_rules! say {
    ($($arg:tt)*) => {
        let _ = writeln!(std::io::stdout(), $($arg)*);
    };
}

/// What the command line asked for.
#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    url: String,
    runs: u32,
    cap: u32,
    /// Only these cases; all when empty.
    only: Vec<String>,
    level: Option<Level>,
    json: Option<PathBuf>,
    transcripts: Option<PathBuf>,
    /// The longest one model request may take.
    timeout: Duration,
    list: bool,
    /// Replay each case's reference turn instead of asking a model: a
    /// check that the cases pass on this build, with no runner.
    reference: bool,
}

const USAGE: &str = "assistant-bench [--model NAME] [--url URL] [--runs N] [--cap N] \
[--case ID[,ID...]] [--level easy|medium|hard] [--json PATH] [--transcripts DIR] \
[--timeout SECONDS] [--list] [--reference]";

fn parse(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut parsed = Args {
        model: DEFAULT_LOCAL_NAME.to_owned(),
        url: DEFAULT_LOCAL_URL.to_owned(),
        runs: 1,
        cap: DEFAULT_STEP_CAP,
        only: Vec::new(),
        level: None,
        json: None,
        transcripts: None,
        timeout: Duration::from_secs(600),
        list: false,
        reference: false,
    };
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        if flag == "--list" || flag == "--reference" {
            parsed.list |= flag == "--list";
            parsed.reference |= flag == "--reference";
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let number = |value: &str| {
            value
                .parse::<u32>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("{flag} takes a whole number above 0, not {value}"))
        };
        match flag.as_str() {
            "--model" => parsed.model = value,
            "--url" => parsed.url = value,
            "--runs" => parsed.runs = number(&value)?,
            "--cap" => parsed.cap = number(&value)?,
            "--timeout" => parsed.timeout = Duration::from_secs(number(&value)?.into()),
            "--case" => parsed.only.extend(value.split(',').map(str::to_owned)),
            "--json" => parsed.json = Some(PathBuf::from(value)),
            "--transcripts" => parsed.transcripts = Some(PathBuf::from(value)),
            "--level" => {
                parsed.level = Some(match value.as_str() {
                    "easy" => Level::Easy,
                    "medium" => Level::Medium,
                    "hard" => Level::Hard,
                    other => return Err(format!("--level is easy, medium or hard, not {other}")),
                });
            }
            other => return Err(format!("no option {other}\n{USAGE}")),
        }
    }
    Ok(parsed)
}

/// The cases `args` pick, or which named ones do not exist.
fn picked(args: &Args) -> Result<Vec<Case>, String> {
    let all = cases();
    let unknown: Vec<&String> = args
        .only
        .iter()
        .filter(|id| !all.iter().any(|case| case.id == id.as_str()))
        .collect();
    if !unknown.is_empty() {
        return Err(format!("no case {unknown:?}; --list names them"));
    }
    Ok(all
        .into_iter()
        .filter(|case| args.only.is_empty() || args.only.iter().any(|id| id == case.id))
        .filter(|case| args.level.is_none_or(|level| case.level == level))
        .collect())
}

fn main() -> ExitCode {
    match bench(parse(std::env::args().skip(1))) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(message) => {
            let _ = writeln!(std::io::stderr(), "assistant-bench: {message}");
            ExitCode::from(2)
        }
    }
}

/// The model as the desktop builds it for a user with default settings
/// and no notes: the system prompt, then the settings context.
fn model(transport: &LoopbackHttp, name: &str) -> ChatModel<LoopbackHttp> {
    let context = cutlass_agent::prompt_context(&Settings::default(), "");
    ChatModel::new(transport.clone(), name).with_context(&context)
}

fn bench(args: Result<Args, String>) -> Result<bool, String> {
    let args = args?;
    let chosen = picked(&args)?;
    if args.list {
        for case in &chosen {
            say!("{:<20} {:<6} {}", case.id, case.level.name(), case.ask);
        }
        return Ok(true);
    }
    if args.reference {
        return replay(&args, &chosen);
    }
    let transport = LoopbackHttp::new(&args.url)
        .map_err(|error| error.to_string())?
        .with_timeout(args.timeout);
    let served = transport
        .models()
        .map_err(|error| format!("cannot reach the runner at {}: {error}", args.url))?;
    if !served.contains(&args.model) {
        return Err(format!(
            "the runner at {} has no model {}; it has {}",
            args.url,
            args.model,
            served.join(", ")
        ));
    }
    say!(
        "{} at {}, {} cases, {} run(s) each, step cap {}",
        args.model,
        args.url,
        chosen.len(),
        args.runs,
        args.cap
    );
    let mut results: Vec<(&Case, u32, Ran)> = Vec::new();
    for run in 1..=args.runs {
        for case in &chosen {
            let helper = || Ok::<_, String>(model(&transport, &args.model));
            let ran = run_case(case, model(&transport, &args.model), helper, args.cap)?;
            say!("{}", line(case, run, &ran));
            if let Some(dir) = &args.transcripts {
                write_transcript(dir, &args.model, case, run, &ran)?;
            }
            results.push((case, run, ran));
        }
    }
    for summary in summary(&results) {
        say!("{summary}");
    }
    if let Some(path) = &args.json {
        let text = serde_json::to_string_pretty(&report(&args, &results))
            .map_err(|error| error.to_string())?;
        std::fs::write(path, text).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(results.iter().all(|(_, _, ran)| ran.passed()))
}

/// Each case's reference turn, run as a model's would be.
fn replay(args: &Args, chosen: &[Case]) -> Result<bool, String> {
    let mut results: Vec<(&Case, u32, Ran)> = Vec::new();
    for case in chosen {
        let helper = || Ok::<_, String>(LocalModel::scripted(Vec::new()));
        let ran = run_case(case, case.reference_model(), helper, args.cap)?;
        say!("{}", line(case, 1, &ran));
        results.push((case, 1, ran));
    }
    for summary in summary(&results) {
        say!("{summary}");
    }
    Ok(results
        .iter()
        .all(|(_, _, ran)| ran.passed() && ran.stats.errors == 0))
}

fn line(case: &Case, run: u32, ran: &Ran) -> String {
    let mark = if ran.passed() { "PASS" } else { "FAIL" };
    format!(
        "{mark} {:<20} {:<6} run {run} {:>3} rounds {:>3} calls {:>2} errors {:>6.1}s  {}",
        case.id,
        case.level.name(),
        ran.stats.rounds,
        ran.stats.calls.len(),
        ran.stats.errors,
        ran.stats.seconds,
        ran.reason()
    )
}

/// Passes by level and overall, and the time a case took.
fn summary(results: &[(&Case, u32, Ran)]) -> Vec<String> {
    let mut lines = Vec::new();
    for level in [Level::Easy, Level::Medium, Level::Hard] {
        let of: Vec<&Ran> = results
            .iter()
            .filter(|(case, _, _)| case.level == level)
            .map(|(_, _, ran)| ran)
            .collect();
        if !of.is_empty() {
            let passed = of.iter().filter(|ran| ran.passed()).count();
            lines.push(format!("{:<6} {passed}/{}", level.name(), of.len()));
        }
    }
    let passed = results.iter().filter(|(_, _, ran)| ran.passed()).count();
    let mut times: Vec<f64> = results
        .iter()
        .map(|(_, _, ran)| ran.stats.seconds)
        .collect();
    times.sort_by(f64::total_cmp);
    let median = times.get(times.len() / 2).copied().unwrap_or_default();
    let total: f64 = times.iter().sum();
    lines.push(format!(
        "total  {passed}/{} passed; a case took {median:.1}s at the median, {total:.0}s in all",
        results.len()
    ));
    lines
}

fn report(args: &Args, results: &[(&Case, u32, Ran)]) -> Value {
    let runs: Vec<Value> = results
        .iter()
        .map(|(case, run, ran)| {
            json!({
                "case": case.id,
                "level": case.level.name(),
                "run": run,
                "passed": ran.passed(),
                "reason": ran.reason(),
                "rounds": ran.stats.rounds,
                "calls": ran.stats.calls,
                "errors": ran.stats.errors,
                "seconds": ran.stats.seconds,
                "answer": ran.outcome.answer,
            })
        })
        .collect();
    json!({
        "model": args.model,
        "url": args.url,
        "runs": args.runs,
        "cap": args.cap,
        "summary": summary(results),
        "results": runs,
    })
}

/// A file name part made of `text`: letters, digits, `.` and `-` only.
fn file_part(text: &str) -> String {
    text.chars()
        .map(|letter| {
            if letter.is_ascii_alphanumeric() || letter == '.' || letter == '-' {
                letter
            } else {
                '-'
            }
        })
        .collect()
}

fn write_transcript(
    dir: &Path,
    model: &str,
    case: &Case,
    run: u32,
    ran: &Ran,
) -> Result<(), String> {
    let dir = dir.join(file_part(model));
    std::fs::create_dir_all(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let path = dir.join(format!("{}-{run}.json", case.id));
    let text = serde_json::to_string_pretty(&json!({
        "case": case.id,
        "ask": case.ask,
        "passed": ran.passed(),
        "reason": ran.reason(),
        "calls": ran.stats.calls,
        "host": format!("{:?}", ran.outcome.asked),
        "messages": ran.messages,
    }))
    .map_err(|error| error.to_string())?;
    std::fs::write(&path, text).map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::{Args, file_part, parse, picked};
    use crate::cases::Level;

    fn args(words: &[&str]) -> Result<Args, String> {
        parse(words.iter().map(|word| (*word).to_owned()))
    }

    #[test]
    fn the_defaults_are_the_assistants_own() {
        let parsed = args(&[]).unwrap();
        assert_eq!(parsed.model, cutlass_settings::DEFAULT_LOCAL_NAME);
        assert_eq!(parsed.url, cutlass_settings::DEFAULT_LOCAL_URL);
        assert_eq!(parsed.cap, cutlass_settings::DEFAULT_STEP_CAP);
        assert_eq!(parsed.runs, 1);
        assert_eq!(picked(&parsed).unwrap().len(), crate::cases::cases().len());
    }

    #[test]
    fn options_pick_the_model_and_the_cases() {
        let parsed = args(&[
            "--model",
            "gemma3:12b",
            "--runs",
            "3",
            "--case",
            "rename,vertical",
            "--level",
            "easy",
        ])
        .unwrap();
        assert_eq!(parsed.model, "gemma3:12b");
        assert_eq!(parsed.runs, 3);
        assert_eq!(parsed.level, Some(Level::Easy));
        let ids: Vec<&str> = picked(&parsed)
            .unwrap()
            .iter()
            .map(|case| case.id)
            .collect();
        assert_eq!(ids, ["rename", "vertical"]);
        // The level narrows what --case names.
        let hard = args(&["--case", "rename", "--level", "hard"]).unwrap();
        assert!(picked(&hard).unwrap().is_empty());
    }

    #[test]
    fn a_wrong_option_or_case_is_named() {
        assert!(args(&["--runs", "0"]).unwrap_err().contains("--runs"));
        assert!(args(&["--runs"]).unwrap_err().contains("needs a value"));
        assert!(args(&["--frob", "1"]).unwrap_err().contains("--frob"));
        assert!(args(&["--level", "expert"]).unwrap_err().contains("expert"));
        let unknown = args(&["--case", "rename,nope"]).unwrap();
        assert!(picked(&unknown).unwrap_err().contains("nope"));
    }

    #[test]
    fn a_model_name_becomes_one_folder_name() {
        assert_eq!(file_part("qwen2.5:7b"), "qwen2.5-7b");
        assert_eq!(
            file_part("hf.co/org/model:Q4_K_M"),
            "hf.co-org-model-Q4-K-M"
        );
    }
}
