//! `cutlass mcp` end to end: the real process, stopped the way a client
//! that quits stops it.

#![cfg(test)]
// Signals are sent with `kill`.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// A home folder and a project in it, both removed when the test ends, so
/// the child reads no settings of the user's and writes its log here.
struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> (Self, PathBuf) {
        let root =
            std::env::temp_dir().join(format!("cutlass-mcp-signal-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("home");
        let project = cutlass_store::create_project(&root).expect("project");
        (Self(root), project)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Start `cutlass mcp` on `project`, rename the project through it, and
/// wait for the answer, so the child holds the project with an edit saved.
/// Its stdin stays open in the child that is returned.
fn serving(home: &Home, project: &Path) -> Child {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cutlass"))
        .arg("mcp")
        .arg(project)
        .env("HOME", &home.0)
        .env_remove("XDG_DATA_HOME")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("cutlass mcp");
    let stdout = child.stdout.take().expect("stdout");
    let (answers, answered) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if answers.send(line).is_err() {
                break;
            }
        }
    });
    let mut ask = |message: serde_json::Value| {
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin
            .write_all(format!("{message}\n").as_bytes())
            .and_then(|()| stdin.flush())
            .expect("write");
        answered
            .recv_timeout(Duration::from_secs(60))
            .expect("an answer")
    };
    // A project opens at a revision of its own, so the client reads it.
    let read = ask(
        serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
        "name":"draft_query","arguments":{"input":"project"}}}),
    );
    let read: serde_json::Value = serde_json::from_str(&read).expect("an answer in JSON");
    let revision: u64 = read["result"]["content"][0]["text"]
        .as_str()
        .and_then(|text| text.strip_prefix("revision="))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|number| number.parse().ok())
        .unwrap_or_else(|| panic!("no revision in {read}"));
    let answer = ask(
        serde_json::json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{
        "name":"draft_apply",
        "arguments":{"expected_revision":revision,
            "requests":[{"op":"set_project_name","name":"kept"}]}}}),
    );
    assert!(
        answer.contains(&format!("revision={} committed=true", revision + 1)),
        "{answer}"
    );
    child
}

/// Ask a `cutlass mcp` of its own for `calls` in turn, close it, and give the
/// texts of its answers.
fn answers(home: &Home, project: &Path, calls: &[(&str, serde_json::Value)]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cutlass"))
        .arg("mcp")
        .arg(project)
        .env("HOME", &home.0)
        .env_remove("XDG_DATA_HOME")
        .env_remove("CUTLASS_LANGUAGE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("cutlass mcp");
    let mut stdin = child.stdin.take().expect("stdin");
    for (id, (name, arguments)) in (1..).zip(calls) {
        let ask = serde_json::json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}});
        stdin.write_all(format!("{ask}\n").as_bytes()).expect("ask");
    }
    drop(stdin);
    let output = child.wait_with_output().expect("the answers");
    assert!(output.status.success(), "{}", output.status);
    String::from_utf8(output.stdout)
        .expect("text")
        .lines()
        .map(|line| {
            let answer: serde_json::Value = serde_json::from_str(line).expect("JSON");
            let text = answer["result"]["content"][0]["text"].as_str();
            text.unwrap_or_else(|| panic!("no text in {answer}"))
                .to_owned()
        })
        .collect()
}

#[test]
fn the_language_set_over_mcp_is_kept_and_its_own_answers_stay_english() {
    let (home, project) = Home::new("language");
    let get = ("settings_get", serde_json::json!({}));
    let search = ("catalog_search", serde_json::json!({"input": "blur"}));
    let first = answers(&home, &project, &[get.clone(), search.clone()]);
    let known = "effect recipe/motion-blur Motion Blur ";
    assert!(first[1].contains(known), "{}", first[1]);
    let generation = |settings: &str| -> u64 {
        let after = settings.split("generation").nth(1).expect("a generation");
        let digits: String = after
            .chars()
            .skip_while(|one| !one.is_ascii_digit())
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().expect("a number")
    };
    let set = |language: &str, generation: u64| {
        let arguments = serde_json::json!({
            "expected_generation": generation,
            "changes": { "language": language },
        });
        ("settings_set", arguments)
    };
    let now = generation(&first[0]);
    let said = answers(&home, &project, &[set("klingon", now), set("JA", now)]);
    assert!(
        said[0].contains("ja") && said[0].contains("日本語"),
        "{said:?}"
    );

    // Another process, as after a restart.
    let later = answers(&home, &project, &[get, search]);
    assert!(later[0].contains(r#""language":"ja""#), "{}", later[0]);
    assert_eq!(later[1], first[1], "the assistant's search is English");
}

/// Send `signal` to `child` and wait for it to end.
fn stopped_by(child: &mut Child, signal: &str) -> ExitStatus {
    let sent = Command::new("kill")
        .arg(format!("-{signal}"))
        .arg(child.id().to_string())
        .status()
        .expect("kill");
    assert!(sent.success(), "kill -{signal}");
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait().expect("wait") {
            return status;
        }
        if Instant::now() >= until {
            let _ = child.kill();
            panic!("cutlass mcp kept running after {signal}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_signal_closes_the_project_while_stdin_is_still_open() {
    for signal in ["INT", "TERM", "HUP"] {
        let (home, project) = Home::new(signal);
        let mut child = serving(&home, &project);
        let status = stopped_by(&mut child, signal);
        assert!(status.success(), "{signal}: {status}");
        let hold = cutlass_store::hold(&project).expect("the lock was let go");
        assert!(!hold.unclean(), "{signal} left the project not closed");
        drop(hold);
        let opened = cutlass_store::open(&project).expect("open");
        assert_eq!(opened.folder.draft.name, "kept", "{signal}");
    }
}

#[test]
fn a_kill_leaves_the_project_marked_and_its_last_save_whole() {
    // The one stop no process can answer: the edit was saved when it was
    // made, and the next open is told the folder was not closed.
    let (home, project) = Home::new("KILL");
    let mut child = serving(&home, &project);
    let status = stopped_by(&mut child, "KILL");
    assert!(!status.success(), "{status}");
    let hold = cutlass_store::hold(&project).expect("a dead holder's lock is free");
    assert!(hold.unclean());
    drop(hold);
    let opened = cutlass_store::open(&project).expect("open");
    assert_eq!(opened.folder.draft.name, "kept");
}
