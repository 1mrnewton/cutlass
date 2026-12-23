//! The tool calls that wait on another program, an MCP server or a
//! sandbox script, run on a thread of their own. They touch nothing of the
//! project or the window, and a slow one takes minutes: run in the frame,
//! as the other calls are, it would hold the window all that time, Stop
//! and Save with it.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cutlass_agent::{McpClient, Switched, ToolCall, ToolOutcome, is_outside, run_outside};

use super::{Shell, log_tool_call};

impl Shell {
    /// Whether `call` is one [`Self::run_outside_tool`] runs. With no
    /// project open none is, and [`Self::run_agent_tool`] says so.
    #[must_use]
    pub fn runs_outside(&self, call: &ToolCall) -> bool {
        is_outside(&call.name) && self.session.is_some()
    }

    /// Start `call` on a thread of its own, on the settings as they are
    /// now; `done` hears the outcome there. A server's call is given up
    /// once `halt` is set. When the thread does not start, or dies, `done`
    /// is dropped unheard.
    pub fn run_outside_tool(
        &mut self,
        call: ToolCall,
        halt: Arc<AtomicBool>,
        done: impl FnOnce(ToolOutcome) + Send + 'static,
    ) {
        let settings = self.settings.clone();
        self.mcp_servers.configure(&settings.mcp_servers);
        let mut mcp = McpClient::new(self.mcp_servers.reach(halt));
        let mut sandbox = Switched::from_settings(
            &settings,
            crate::sandbox::local_sandbox(crate::sandbox::this_program(), self.project_folder()),
        );
        let spawned = std::thread::Builder::new()
            .name("assistant tool".to_owned())
            .spawn(move || {
                let started = std::time::Instant::now();
                let outcome = run_outside(&call, &settings, &mut sandbox, &mut mcp);
                log_tool_call("assistant", &call, &outcome, started.elapsed());
                done(outcome);
            });
        if let Err(error) = spawned {
            cutlass_logger::warn!("the tool's thread did not start: {error}");
        }
    }
}

#[cfg(test)]
#[cfg(unix)]
pub(crate) mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use cutlass_agent::{Forward, ToolCall, ToolOutcome, ToolSink};
    use cutlass_model::Draft;
    use cutlass_settings::{McpServer, Settings};
    use cutlass_store::Folder;

    use crate::shell::Shell;
    use crate::shell::tests::Temp;

    /// A server that answers `echo` and never answers `slow`.
    const SERVER: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"name":"slow"'*) ;;
    *'"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{}}\n' "$id" ;;
    *'"tools/call"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"echo: ok"}]}}\n' "$id" ;;
  esac
done
"#;

    /// A window on an empty project at `folder`, with that server on.
    pub(crate) fn window(folder: &std::path::Path) -> Shell {
        Folder::new(Draft::empty("draft")).save(folder).unwrap();
        let mut settings = Settings::default();
        settings.mcp_servers.push(McpServer {
            name: "local".to_owned(),
            enabled: true,
            command: "/bin/sh".to_owned(),
            args: vec!["-c".to_owned(), SERVER.to_owned()],
            ..McpServer::default()
        });
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, settings);
        shell.open_folder(folder).unwrap();
        shell
    }

    pub(crate) fn mcp(tool: &str) -> ToolCall {
        ToolCall {
            id: "1".to_owned(),
            name: "mcp.call".to_owned(),
            arguments: format!("local\n{tool}\n{{}}"),
        }
    }

    #[test]
    fn a_forwarded_call_to_a_slow_server_holds_up_neither_the_window_nor_other_callers() {
        let temp = Temp::new();
        let mut desktop = window(&temp.path);
        desktop.listen(Arc::new(|| {}));
        let (address, token) = cutlass_store::held_address(&temp.path).unwrap();
        let ask = |call: ToolCall| {
            let mut forward = Forward::connect(&address, &token).unwrap();
            std::thread::spawn(move || forward.run_tool(&call))
        };
        let slow = ask(mcp("slow"));
        let began = Instant::now();
        while !desktop.serve_forwarded() {
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(2));
        }
        // The window has its thread back while the server keeps silent.
        let query = ask(ToolCall {
            id: "2".to_owned(),
            name: "draft.query".to_owned(),
            arguments: "project".to_owned(),
        });
        while !query.is_finished() {
            desktop.serve_forwarded();
            assert!(began.elapsed() < Duration::from_secs(20), "it was held up");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!query.join().unwrap().is_error);
        assert!(!slow.is_finished());
        // Closing the window stops the server, which ends the call.
        drop(desktop);
        assert!(slow.join().unwrap().is_error);
        assert!(began.elapsed() < Duration::from_secs(30));
    }

    /// Start the call that never answers on `shell`; what hears it end.
    fn slow_call(shell: &mut Shell) -> std::sync::mpsc::Receiver<ToolOutcome> {
        let (done, outcome) = std::sync::mpsc::channel();
        shell.run_outside_tool(mcp("slow"), Arc::default(), move |outcome| {
            let _ = done.send(outcome);
        });
        // Let the request reach the server.
        assert!(outcome.recv_timeout(Duration::from_millis(400)).is_err());
        outcome
    }

    #[test]
    fn a_server_changed_in_settings_ends_the_call_waiting_on_it() {
        let changes: [fn(&mut Settings); 3] = [
            // Taken out.
            |settings| settings.mcp_servers.clear(),
            // Switched off.
            |settings| settings.mcp_servers[0].enabled = false,
            // Another program.
            |settings| settings.mcp_servers[0].args = vec!["-c".to_owned(), "cat".to_owned()],
        ];
        for change in changes {
            let temp = Temp::new();
            let mut desktop = window(&temp.path);
            let outcome = slow_call(&mut desktop);
            let began = Instant::now();
            // As the Settings window does it, with no other call made.
            desktop.update_settings(change);
            let outcome = outcome
                .recv_timeout(Duration::from_secs(10))
                .expect("the call ends with its server");
            assert!(outcome.is_error, "{}", outcome.content);
            assert!(began.elapsed() < Duration::from_secs(10));
        }
        // A setting that is not the server's leaves the call alone.
        let temp = Temp::new();
        let mut desktop = window(&temp.path);
        let outcome = slow_call(&mut desktop);
        desktop.update_settings(|settings| {
            settings.mcp_servers[0].name.clone_from(&"local".to_owned())
        });
        desktop.update_settings(|settings| settings.sandbox.local = !settings.sandbox.local);
        assert!(outcome.recv_timeout(Duration::from_millis(400)).is_err());
    }

    #[test]
    fn a_forwarded_call_to_a_server_is_answered() {
        let temp = Temp::new();
        let mut desktop = window(&temp.path);
        desktop.listen(Arc::new(|| {}));
        let (address, token) = cutlass_store::held_address(&temp.path).unwrap();
        let mut forward = Forward::connect(&address, &token).unwrap();
        let caller = std::thread::spawn(move || {
            let said = forward.run_tool(&mcp("echo"));
            let script = forward.run_tool(&ToolCall {
                id: "2".to_owned(),
                name: "sandbox.run".to_owned(),
                arguments: "\"http://x\"".to_owned(),
            });
            (said, script)
        });
        let began = Instant::now();
        while !caller.is_finished() {
            desktop.serve_forwarded();
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(2));
        }
        let (said, script) = caller.join().unwrap();
        assert!(!said.is_error, "{}", said.content);
        assert_eq!(said.content, "echo: ok");
        // The checks before a script runs are the same on this path.
        assert!(script.is_error);
        assert!(script.content.contains("no network"), "{}", script.content);
    }
}
