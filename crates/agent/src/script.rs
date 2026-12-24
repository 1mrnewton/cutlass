//! The local runner's language: Rhai, run in a child process.
//!
//! Rhai has no file, socket, process or environment calls, and module
//! imports are compiled out, so a script reaches nothing but its input.
//! Limits on operations, depth, strings, arrays and maps stop a runaway
//! script. Those bound one value and not how many are held, and one
//! operation can build far more than it may keep, so the memory the process
//! takes is watched from the call's start until its answer is written, and
//! the child ends itself when it is over. The answer has a size limit of its
//! own, as values that share one string are small until they are written
//! out. The parent also kills the child after a wall-clock limit
//! ([`ProcessExecutor`](crate::ProcessExecutor)).

use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rhai::{Array, Blob, Dynamic, Engine, EvalAltResult, ImmutableString, Map, Position, Scope};
use serde_json::Value;

use crate::sandbox::{ANSWER_LIMIT, SandboxError, ScriptCall};

/// The most memory a script may take, in bytes: some thirty arrays of the
/// longest length, and little beside what the editor itself uses.
const MEMORY_LIMIT: usize = 512 << 20;

/// How often the memory is looked at. A script fills some megabytes in it.
const LOOK_EVERY: Duration = Duration::from_millis(5);

/// The longest string a script may hold, in bytes.
const STRING_LIMIT: usize = 4 << 20;

/// How deep an answer's lists and maps may nest: what the reader of the
/// child's answer takes.
const ANSWER_DEPTH: usize = 120;

fn engine() -> Engine {
    let mut engine = Engine::new();
    engine.set_max_operations(50_000_000);
    engine.set_max_call_levels(64);
    engine.set_max_expr_depths(128, 64);
    engine.set_max_string_size(STRING_LIMIT);
    engine.set_max_array_size(1 << 20);
    engine.set_max_map_size(1 << 16);
    // `print` and `debug` would write into the answer; they say nothing.
    engine.on_print(|_| {});
    engine.on_debug(|_, _, _| {});
    engine.disable_symbol("eval");
    // Rhai's own `replace` builds its whole result before any limit is
    // asked, so two short strings made gigabytes. These say no first.
    engine.register_fn(
        "replace",
        |text: &mut ImmutableString, find: &str, with: &str| -> Result<(), Box<EvalAltResult>> {
            replace(text, find, with)
        },
    );
    engine.register_fn(
        "replace",
        |text: &mut ImmutableString, find: char, with: &str| -> Result<(), Box<EvalAltResult>> {
            replace(text, find.encode_utf8(&mut [0; 4]), with)
        },
    );
    engine
}

/// `text` with each `find` replaced by `with`, refused before it is built
/// when it would be longer than a string may be.
fn replace(text: &mut ImmutableString, find: &str, with: &str) -> Result<(), Box<EvalAltResult>> {
    if text.is_empty() {
        return Ok(());
    }
    let found = text.matches(find).count();
    let kept = text.len().saturating_sub(found.saturating_mul(find.len()));
    if kept.saturating_add(found.saturating_mul(with.len())) > STRING_LIMIT {
        return Err(EvalAltResult::ErrorDataTooLarge(
            "Length of string".to_owned(),
            Position::NONE,
        )
        .into());
    }
    *text = text.replace(find, with).into();
    Ok(())
}

/// Run `source` with `input` (JSON) bound to the variable `input`; the
/// script's last value comes back as JSON text. In this process a script
/// over its memory is stopped at its next operation; only the child of
/// [`serve_script`] is ended in the middle of one.
pub fn run_script(source: &str, input_json: &str) -> Result<String, SandboxError> {
    run_within(source, input_json, MEMORY_LIMIT)
}

/// [`run_script`], stopped once the process has grown by `memory` bytes.
fn run_within(source: &str, input_json: &str, memory: usize) -> Result<String, SandboxError> {
    watched(memory, &|| {}, |over| {
        answer_of(source, input_json, memory, over)
    })?
}

fn over_memory(memory: usize) -> String {
    format!(
        "the script held more than {} MB of memory and was stopped",
        memory >> 20
    )
}

/// Do `work` while the memory this process holds is watched. Once it has
/// grown by `memory` bytes the flag handed to `work` is set and `found` is
/// called, from the watching thread. The watching ends with `work`.
fn watched<T>(
    memory: usize,
    found: &(dyn Fn() + Sync),
    work: impl FnOnce(&Arc<AtomicBool>) -> T,
) -> Result<T, SandboxError> {
    let ceiling = held().saturating_add(memory);
    let over = Arc::new(AtomicBool::new(false));
    let (running, ended) = mpsc::channel::<()>();
    std::thread::scope(|threads| {
        let over = &over;
        std::thread::Builder::new()
            .name("script-memory".to_owned())
            .spawn_scoped(threads, move || {
                while ended.recv_timeout(LOOK_EVERY) == Err(RecvTimeoutError::Timeout) {
                    if held() > ceiling {
                        over.store(true, Ordering::Relaxed);
                        found();
                        return;
                    }
                }
            })
            .map_err(|error| SandboxError::Executor(error.to_string()))?;
        let done = work(over);
        drop(running);
        Ok(done)
    })
}

/// Evaluate the script and write its value as JSON. `over` is what the
/// watcher found: it is asked at each operation.
fn answer_of(
    source: &str,
    input_json: &str,
    memory: usize,
    over: &Arc<AtomicBool>,
) -> Result<String, SandboxError> {
    let input: Value = serde_json::from_str(input_json).map_err(|_| SandboxError::NotJson)?;
    let input: Dynamic = rhai::serde::to_dynamic(&input)
        .map_err(|error| SandboxError::Executor(error.to_string()))?;
    let mut scope = Scope::new();
    scope.push("input", input);
    let mut engine = engine();
    let seen = Arc::clone(over);
    // Asked at each operation, so it only reads what the watcher found.
    engine.on_progress(move |_| seen.load(Ordering::Relaxed).then_some(Dynamic::UNIT));
    let value = engine
        .eval_with_scope::<Dynamic>(&mut scope, source)
        .map_err(|error| {
            SandboxError::Executor(if over.load(Ordering::Relaxed) {
                over_memory(memory)
            } else {
                error.to_string()
            })
        })?;
    // Values that share one string are small while the script runs and
    // large written out, so the answer is weighed before it is copied.
    let mut room = ANSWER_LIMIT;
    weigh(&value, 0, &mut room)?;
    let value: Value = rhai::serde::from_dynamic(&value)
        .map_err(|error| SandboxError::Executor(error.to_string()))?;
    let text = value.to_string();
    if over.load(Ordering::Relaxed) {
        return Err(SandboxError::Executor(over_memory(memory)));
    }
    if text.len() > ANSWER_LIMIT {
        return Err(too_large());
    }
    Ok(text)
}

fn too_large() -> SandboxError {
    SandboxError::Executor(format!(
        "the script's answer is larger than {} MB; end the script with less",
        ANSWER_LIMIT >> 20
    ))
}

/// Take what `value` is at least as JSON text out of `room`, or refuse it
/// once there is none left. No value is copied.
fn weigh(value: &Dynamic, depth: usize, room: &mut usize) -> Result<(), SandboxError> {
    fn take(room: &mut usize, bytes: usize) -> Result<(), SandboxError> {
        *room = room.checked_sub(bytes).ok_or_else(too_large)?;
        Ok(())
    }
    if depth > ANSWER_DEPTH {
        return Err(SandboxError::Executor(format!(
            "the script's answer nests lists and maps more than {ANSWER_DEPTH} deep"
        )));
    }
    if let Some(text) = value.read_lock::<ImmutableString>() {
        take(room, text.len().saturating_add(2))
    } else if let Some(items) = value.read_lock::<Array>() {
        take(room, 2)?;
        items.iter().try_for_each(|item| {
            take(room, 1)?;
            weigh(item, depth + 1, room)
        })
    } else if let Some(items) = value.read_lock::<Map>() {
        take(room, 2)?;
        items.iter().try_for_each(|(key, item)| {
            take(room, key.len().saturating_add(4))?;
            weigh(item, depth + 1, room)
        })
    } else if let Some(bytes) = value.read_lock::<Blob>() {
        // Written as a list of numbers.
        take(room, bytes.len().saturating_mul(2).saturating_add(2))
    } else {
        take(room, 1)
    }
}

/// The memory this process holds, in bytes; 0 where the system does not say.
fn held() -> usize {
    memory_stats::memory_stats().map_or(0, |stats| stats.physical_mem)
}

/// The child's side: one [`ScriptCall`] as JSON on stdin, and on stdout the
/// result as `{"ok": <json>}` or `{"error": "<message>"}`.
///
/// The memory is watched until the answer is written. A script over it is
/// answered for from the watching thread, at once, and then `end` is
/// called: the child process ends itself there, as the script may be in the
/// middle of one operation that would go on taking memory.
pub fn serve_script(
    input: &mut dyn Read,
    output: &mut (dyn Write + Send),
    end: &(dyn Fn() + Sync),
) -> std::io::Result<()> {
    serve_within(input, output, end, MEMORY_LIMIT)
}

/// [`serve_script`], with the script over its memory at `memory` bytes.
fn serve_within(
    input: &mut dyn Read,
    output: &mut (dyn Write + Send),
    end: &(dyn Fn() + Sync),
    memory: usize,
) -> std::io::Result<()> {
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    // The writer, until an answer is written through it: one answer only.
    let output = Mutex::new(Some(output));
    let write = |answer: &str| -> std::io::Result<()> {
        let mut output = output
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match output.take() {
            Some(output) => {
                output.write_all(answer.as_bytes())?;
                output.flush()
            }
            None => Ok(()),
        }
    };
    let error = |message: &str| serde_json::json!({ "error": message }).to_string();
    let found = || {
        let _ = write(&error(&over_memory(memory)));
        end();
    };
    let served = watched(memory, &found, |over| {
        let answer = match serde_json::from_str::<ScriptCall>(&text) {
            Ok(call) => match answer_of(&call.source, &call.input, memory, over) {
                Ok(json) => format!("{{\"ok\":{json}}}"),
                Err(SandboxError::Executor(message)) => error(&message),
                Err(other) => error(&other.to_string()),
            },
            Err(bad) => error(&format!("bad call: {bad}")),
        };
        write(&answer)
    });
    match served {
        Ok(written) => written,
        Err(failed) => write(&error(&failed.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use super::{held, run_script, run_within, serve_script, serve_within};
    use crate::sandbox::SandboxError;

    /// One script at a time: each is judged by what the whole process
    /// holds, and a test here fills hundreds of megabytes.
    fn alone() -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[test]
    fn a_script_reads_its_input_and_returns_json() {
        let _alone = alone();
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
        let _alone = alone();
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
        let _alone = alone();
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
    fn an_answer_that_is_small_held_and_large_written_is_refused_before_it_is_copied() {
        let _alone = alone();
        let refused = Err(SandboxError::Executor(
            "the script's answer is larger than 8 MB; end the script with less".to_owned(),
        ));
        // A thousand names for one megabyte: little held, a gigabyte as JSON.
        let map =
            r#"let s=""; s.pad(1000000,"x"); let m=#{}; for i in 0..1000 { m[`k${i}`]=s; } m"#;
        let list = r#"let s=""; s.pad(1000000,"x"); let a=[]; a.pad(1000,0); for i in 0..1000 { a[i]=s; } a"#;
        // Text that is short held and six times as long written.
        let escaped = r#"let s=""; s.pad(2000000,"\x01"); s"#;
        // Had the gigabyte been built on the way to saying no, the answer
        // would be that the script held too much.
        for source in [map, list] {
            assert_eq!(run_within(source, "{}", 128 << 20), refused, "{source}");
        }
        assert_eq!(run_script(escaped, "{}"), refused);
        // An answer under the limit is given, shared strings and all.
        let fits = r#"let s=""; s.pad(1000000,"x"); [s, s, s, #{ a: s }].len()"#;
        assert_eq!(run_script(fits, "{}").unwrap(), "4");
        let four = r#"let s=""; s.pad(1000000,"x"); [s, s, s, #{ a: s }]"#;
        assert_eq!(run_script(four, "{}").unwrap().len(), 4_000_000 + 19);
        // Deeper than the reader of the answer takes is said so.
        let deep = "let a = []; for i in 0..200 { a = [a]; } a";
        assert!(
            matches!(run_script(deep, "{}"), Err(SandboxError::Executor(why)) if why.contains("deep"))
        );
    }

    #[test]
    fn replacing_is_refused_before_a_too_long_string_is_built() {
        let _alone = alone();
        // 32768 short finds, each to become 98304 bytes: 3 GB in one step.
        // Built first, it would be answered as held memory.
        for source in [
            r#"let s = ""; s.pad(32768, "a"); let t = ""; t.pad(98304, "b"); s.replace("a", t); 1"#,
            r#"let s = ""; s.pad(32768, "a"); let t = ""; t.pad(98304, "b"); s.replace('a', t); 1"#,
            r#"let s = ""; s.pad(32768, "a"); let t = ""; t.pad(98304, "b"); s.replace("", t); 1"#,
        ] {
            let refused = run_within(source, "{}", 128 << 20);
            assert!(
                matches!(&refused, Err(SandboxError::Executor(why)) if why.contains("Length of string too large")),
                "{source}: {refused:?}"
            );
        }
        // Replacing still replaces, by text and by character, up to the limit.
        for (source, answer) in [
            (
                r#"let s = "hello, hello"; s.replace("hello", "hey"); s"#,
                r#""hey, hey""#,
            ),
            (
                r#"let s = "hello"; s.replace('l', "(^)"); s"#,
                r#""he(^)(^)o""#,
            ),
            (r#"let s = "hello"; s.replace("l", '*'); s"#, r#""he**o""#),
            (r#"let s = "hello"; s.replace('l', 'L'); s"#, r#""heLLo""#),
            (r#"let s = ""; s.replace("a", "b"); s"#, r#""""#),
            (r#"let s = "ab"; s.replace("", "-"); s"#, r#""-a-b-""#),
            (
                r#"let s = ""; s.pad(1024, "a"); let t = ""; t.pad(4096, "b"); s.replace("a", t); s.len()"#,
                "4194304",
            ),
        ] {
            assert_eq!(run_script(source, "{}").unwrap(), answer, "{source}");
        }
    }

    #[test]
    fn the_child_answers_ok_or_error() {
        let _alone = alone();
        let mut out = Vec::new();
        serve_script(
            &mut &br#"{"source":"input.a * 2","input":"{\"a\":21}"}"#[..],
            &mut out,
            &|| {},
        )
        .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), r#"{"ok":42}"#);
        let mut out = Vec::new();
        serve_script(&mut &b"{}"[..], &mut out, &|| {}).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("bad call"));
    }

    #[test]
    fn a_child_over_its_memory_answers_once_and_is_told_to_end() {
        let _alone = alone();
        use std::sync::atomic::{AtomicU32, Ordering};

        // Sixty arrays of the longest length, a gigabyte, kept one a call.
        assert!(held() > 0, "this system does not say what is held");
        let call = serde_json::json!({
            "source": "fn f(n) { let a = []; a.pad(1048576, 0); if n > 0 { f(n - 1); } a.len() } f(60)",
            "input": "{}",
        })
        .to_string();
        let ended = AtomicU32::new(0);
        let mut out = Vec::new();
        let end = || {
            ended.fetch_add(1, Ordering::Relaxed);
        };
        serve_within(&mut call.as_bytes(), &mut out, &end, 64 << 20).unwrap();
        // The watcher wrote the answer and asked for the end; the script,
        // stopped here at its next operation, added nothing to it.
        assert_eq!(
            String::from_utf8(out).unwrap(),
            r#"{"error":"the script held more than 64 MB of memory and was stopped"}"#
        );
        assert_eq!(ended.load(Ordering::Relaxed), 1);
    }
}
