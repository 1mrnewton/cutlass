//! The local runner's language: Rhai, run in a child process.
//!
//! Rhai has no file, socket, process or environment calls, and module
//! imports are compiled out, so a script reaches nothing but its input.
//! Limits on operations, depth, strings, arrays and maps stop a runaway
//! script. Those bound one value and not how many are held, so the memory
//! the process takes is watched too. The parent also kills the child after a wall-clock limit
//! ([`ProcessExecutor`](crate::ProcessExecutor)).

use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use rhai::{Dynamic, Engine, Scope};
use serde_json::Value;

use crate::sandbox::{SandboxError, ScriptCall};

/// The most memory a script may take, in bytes: some thirty arrays of the
/// longest length, and little beside what the editor itself uses.
const MEMORY_LIMIT: usize = 512 << 20;

/// How often the memory is looked at. A script fills some megabytes in it.
const LOOK_EVERY: Duration = Duration::from_millis(5);

fn engine() -> Engine {
    let mut engine = Engine::new();
    engine.set_max_operations(50_000_000);
    engine.set_max_call_levels(64);
    engine.set_max_expr_depths(128, 64);
    engine.set_max_string_size(4 << 20);
    engine.set_max_array_size(1 << 20);
    engine.set_max_map_size(1 << 16);
    // `print` and `debug` would write into the answer; they say nothing.
    engine.on_print(|_| {});
    engine.on_debug(|_, _, _| {});
    engine.disable_symbol("eval");
    engine
}

/// Run `source` with `input` (JSON) bound to the variable `input`; the
/// script's last value comes back as JSON text.
pub fn run_script(source: &str, input_json: &str) -> Result<String, SandboxError> {
    run_within(source, input_json, MEMORY_LIMIT)
}

/// [`run_script`], stopped once the process has grown by `memory` bytes.
fn run_within(source: &str, input_json: &str, memory: usize) -> Result<String, SandboxError> {
    let ceiling = held().saturating_add(memory);
    let input: Value = serde_json::from_str(input_json).map_err(|_| SandboxError::NotJson)?;
    let input: Dynamic = rhai::serde::to_dynamic(&input)
        .map_err(|error| SandboxError::Executor(error.to_string()))?;
    let mut scope = Scope::new();
    scope.push("input", input);

    let over = Arc::new(AtomicBool::new(false));
    let mut engine = engine();
    let seen = Arc::clone(&over);
    // Asked at each operation, so it only reads what the watcher found.
    engine.on_progress(move |_| seen.load(Ordering::Relaxed).then_some(Dynamic::UNIT));
    let (running, ended) = mpsc::channel::<()>();
    let value = std::thread::scope(|threads| {
        let over = &over;
        std::thread::Builder::new()
            .name("script-memory".to_owned())
            .spawn_scoped(threads, move || {
                while ended.recv_timeout(LOOK_EVERY) == Err(RecvTimeoutError::Timeout) {
                    if held() > ceiling {
                        over.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            })
            .map_err(|error| SandboxError::Executor(error.to_string()))?;
        let value = engine.eval_with_scope::<Dynamic>(&mut scope, source);
        // The watcher ends with the script.
        drop(running);
        value.map_err(|error| {
            SandboxError::Executor(if over.load(Ordering::Relaxed) {
                format!(
                    "the script held more than {} MB of memory and was stopped",
                    memory >> 20
                )
            } else {
                error.to_string()
            })
        })
    })?;
    let value: Value = rhai::serde::from_dynamic(&value)
        .map_err(|error| SandboxError::Executor(error.to_string()))?;
    Ok(value.to_string())
}

/// The memory this process holds, in bytes; 0 where the system does not say.
fn held() -> usize {
    memory_stats::memory_stats().map_or(0, |stats| stats.physical_mem)
}

/// The child's side: one [`ScriptCall`] as JSON on stdin, and on stdout the
/// result as `{"ok": <json>}` or `{"error": "<message>"}`.
pub fn serve_script(input: &mut dyn Read, output: &mut dyn Write) -> std::io::Result<()> {
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    let answer = match serde_json::from_str::<ScriptCall>(&text) {
        Ok(call) => match run_script(&call.source, &call.input) {
            Ok(json) => format!("{{\"ok\":{json}}}"),
            Err(SandboxError::Executor(message)) => {
                serde_json::json!({ "error": message }).to_string()
            }
            Err(error) => serde_json::json!({ "error": error.to_string() }).to_string(),
        },
        Err(error) => serde_json::json!({ "error": format!("bad call: {error}") }).to_string(),
    };
    output.write_all(answer.as_bytes())?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::{held, run_script, run_within, serve_script};
    use crate::sandbox::SandboxError;

    #[test]
    fn a_script_reads_its_input_and_returns_json() {
        let source = r#"
            let gaps = [];
            let clips = input.clips;
            for i in 1..clips.len() {
                let end = clips[i - 1].start + clips[i - 1].length;
                if clips[i].start > end {
                    gaps.push(#{ start: end, length: clips[i].start - end });
                }
            }
            #{ gaps: gaps, count: gaps.len() }
        "#;
        let input = r#"{"clips":[{"start":0,"length":10},{"start":15,"length":5},{"start":20,"length":1}]}"#;
        let out: serde_json::Value =
            serde_json::from_str(&run_script(source, input).unwrap()).unwrap();
        assert_eq!(
            out,
            serde_json::json!({"gaps":[{"start":10,"length":5}],"count":1})
        );
    }

    #[test]
    fn a_script_has_no_files_no_imports_no_eval_and_stops_when_it_runs_away() {
        for source in [
            r#"import "x" as x; 1"#,
            r#"eval("1")"#,
            r#"open_file("/etc/passwd")"#,
            "loop { }",
            "fn f(n) { f(n + 1) } f(0)",
        ] {
            assert!(
                matches!(run_script(source, "{}"), Err(SandboxError::Executor(_))),
                "{source}"
            );
        }
        assert_eq!(run_script("1", "not json"), Err(SandboxError::NotJson));
        // Printing does not leak into the answer.
        assert_eq!(run_script(r#"print("hi"); 2"#, "{}").unwrap(), "2");
    }

    #[test]
    fn a_script_that_holds_many_large_values_is_stopped_for_its_memory() {
        assert!(held() > 0, "this system does not say what is held");
        // Each line copies the array, 16 MB, in one operation: 6 GB in all.
        let many: String = (0..400)
            .map(|index| format!("let b{index} = a; b{index}[0] = {index};\n"))
            .collect();
        let copies = format!("let a = []; a.pad(1048576, 0);\n{many}1");
        // The same through calls that each keep one.
        let calls =
            "fn f(n) { let a = []; a.pad(1048576, 0); if n > 0 { f(n - 1); } a.len() } f(60)";
        for source in [copies.as_str(), calls] {
            assert_eq!(
                run_within(source, "{}", 128 << 20),
                Err(SandboxError::Executor(
                    "the script held more than 128 MB of memory and was stopped".to_owned()
                ))
            );
        }
        // Large values let go of as it runs are not held.
        let churn = "let a = []; a.pad(1048576, 0); let n = 0; \
                     for i in 0..100 { let b = a; b[0] = i; n += b.len(); } n";
        assert_eq!(run_within(churn, "{}", 128 << 20).unwrap(), "104857600");
    }

    #[test]
    fn the_child_answers_ok_or_error() {
        let mut out = Vec::new();
        serve_script(
            &mut &br#"{"source":"input.a * 2","input":"{\"a\":21}"}"#[..],
            &mut out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), r#"{"ok":42}"#);
        let mut out = Vec::new();
        serve_script(&mut &b"{}"[..], &mut out).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("bad call"));
    }
}
