//! `cutlass mcp` ended from outside, as an agent's host ends it on Windows,
//! where no signal asks first.

#![cfg(test)]
#![cfg(target_os = "windows")]

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

/// The server checks the GPU in a process of its own, which inherits the
/// server's handles. So the server's output closes only once that process
/// is gone too, and a check that ran on kept it open for as long as it ran.
#[test]
fn a_server_that_is_ended_takes_its_gpu_check_with_it() {
    let home = std::env::temp_dir().join(format!("cutlass-mcp-ended-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).expect("home");
    let project = cutlass_store::create_project(&home).expect("project");
    let mut server = Command::new(env!("CARGO_BIN_EXE_cutlass"))
        .arg("mcp")
        .arg(&project)
        .env("HOME", &home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("cutlass mcp");
    let mut said = BufReader::new(server.stdout.take().expect("stdout"));
    // An answer: the server is up, and it began its check before it served.
    let ask = serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
        "name":"draft_query","arguments":{"input":"project"}}});
    let stdin = server.stdin.as_mut().expect("stdin");
    stdin
        .write_all(format!("{ask}\n").as_bytes())
        .and_then(|()| stdin.flush())
        .expect("ask");
    let mut answer = String::new();
    said.read_line(&mut answer).expect("an answer");
    assert!(answer.contains("revision="), "{answer}");

    server.kill().expect("end the server");
    server.wait().expect("the server ended");
    let (send, closed) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = said.read_to_end(&mut Vec::new());
        let _ = send.send(());
    });
    let gone = closed.recv_timeout(Duration::from_secs(5)).is_ok();
    let _ = std::fs::remove_dir_all(&home);
    assert!(gone, "a process the server started outlived it");
}
