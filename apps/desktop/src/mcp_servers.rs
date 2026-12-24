//! The MCP servers the user added in Settings › Assistant, reached for
//! `mcp.call`: a local program spoken to on its stdin and stdout, or a
//! remote URL spoken to with HTTP posts.
//!
//! A server starts on its first call and stays up for the next ones. It is
//! stopped when its settings change, when it fails, and when Cutlass
//! quits. A server may take minutes to answer, so a call can be made from
//! any thread, through a [`Reach`]; calls to one server take turns.
//! Whether a server may be called at all is the agent's check
//! (`McpClient`), against the enabled switch the user set; turning a
//! remote one on asked the user then.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
#[cfg(any(windows, test))]
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use cutlass_agent::{McpConnection, McpError, McpTransport, McpWire};
use cutlass_settings::McpServer;

/// How long a server may take to answer one message.
const ANSWER_WITHIN: Duration = Duration::from_secs(120);

/// How often a call that waits looks at whether it was given up.
const LOOK_EVERY: Duration = Duration::from_millis(50);

/// The servers that may be called, by name, each with the settings it is
/// started with.
#[derive(Default)]
pub struct McpServers {
    known: BTreeMap<String, Server>,
}

/// One server, started or not. Dropping it stops its program, and with it
/// a call another thread is waiting in.
struct Server {
    settings: McpServer,
    line: Line,
    program: Program,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.program.close();
    }
}

/// The connection to one server, none until its first call. It is locked
/// for as long as a call runs.
type Line = Arc<Mutex<Option<McpConnection<Wire>>>>;

/// The program of a local server, stopped from any thread while a call
/// still waits on it.
#[derive(Clone, Default)]
struct Program(Arc<Mutex<Seat>>);

#[derive(Default)]
struct Seat {
    child: Option<Child>,
    /// The server went away: nothing is started for it again.
    closed: bool,
}

impl Program {
    fn seat(&self) -> MutexGuard<'_, Seat> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keep `child` as the running program; false when the server went
    /// away meanwhile, and `child` is stopped.
    fn hold(&self, mut child: Child) -> bool {
        let mut seat = self.seat();
        if seat.closed {
            end(&mut child);
            return false;
        }
        seat.child = Some(child);
        true
    }

    fn stop(&self) {
        if let Some(mut child) = self.seat().child.take() {
            end(&mut child);
        }
    }

    fn close(&self) {
        self.seat().closed = true;
        self.stop();
    }

    fn running(&self) -> bool {
        self.seat()
            .child
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(None)))
    }
}

fn end(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

impl McpServers {
    /// Take the servers in `servers` as the ones that may be started. A
    /// running server whose settings changed, that was switched off or
    /// that went away is stopped, and a call waiting on it ends.
    pub fn configure(&mut self, servers: &[McpServer]) {
        let mut before = std::mem::take(&mut self.known);
        for server in servers {
            if self.known.contains_key(&server.name) {
                continue;
            }
            let kept = before
                .remove(&server.name)
                .filter(|known| same_place(server, &known.settings))
                .filter(|known| server.enabled || !known.settings.enabled);
            self.known.insert(
                server.name.clone(),
                match kept {
                    // The same place, as it is set now.
                    Some(mut known) => {
                        known.settings = server.clone();
                        known
                    }
                    None => Server {
                        settings: server.clone(),
                        line: Line::default(),
                        program: Program::default(),
                    },
                },
            );
        }
    }

    /// The names of the servers connected now.
    #[must_use]
    pub fn running(&self) -> Vec<String> {
        self.known
            .iter()
            .filter(|(_, server)| match server.line.try_lock() {
                Ok(line) => line.is_some(),
                Err(TryLockError::WouldBlock) => true,
                Err(TryLockError::Poisoned(line)) => line.get_ref().is_some(),
            })
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// The servers as they are now, for a call made from any thread and
    /// given up once `halt` is set.
    #[must_use]
    pub fn reach(&self, halt: Arc<AtomicBool>) -> Reach {
        Reach {
            servers: self
                .known
                .iter()
                .map(|(name, server)| {
                    let parts = (
                        server.settings.clone(),
                        Arc::clone(&server.line),
                        server.program.clone(),
                    );
                    (name.clone(), parts)
                })
                .collect(),
            halt,
        }
    }
}

impl McpTransport for McpServers {
    fn call(&mut self, server_name: &str, tool: &str, arguments: &str) -> Result<String, McpError> {
        self.reach(Arc::default())
            .call(server_name, tool, arguments)
    }
}

/// [`McpServers`] from another thread. It keeps no server alive: one
/// whose settings change is stopped under it.
pub struct Reach {
    servers: BTreeMap<String, (McpServer, Line, Program)>,
    halt: Arc<AtomicBool>,
}

impl McpTransport for Reach {
    fn call(&mut self, server_name: &str, tool: &str, arguments: &str) -> Result<String, McpError> {
        let Some((server, line, program)) = self.servers.get(server_name) else {
            return Err(McpError::Unknown {
                name: server_name.to_owned(),
            });
        };
        let mut line = self.turn(server_name, line)?;
        let connection = match &mut *line {
            Some(connection) => connection,
            none => {
                let wire = Wire::start(server, program).map_err(|error| hidden(error, server))?;
                cutlass_logger::info!("mcp server {server_name} started ({})", server.kind);
                none.insert(McpConnection::new(wire, server_name))
            }
        };
        connection.wire_mut().halt_on(&self.halt);
        let answer = connection
            .call(tool, arguments)
            .map_err(|error| hidden(error, server));
        if let Err(error) = &answer
            && connection.wire_mut().broken()
        {
            cutlass_logger::warn!("mcp server {server_name} stopped: {error}");
            *line = None;
        }
        answer
    }
}

impl Reach {
    /// The server's connection, once the call before this one is done
    /// with it.
    fn turn<'a>(
        &self,
        name: &str,
        line: &'a Line,
    ) -> Result<MutexGuard<'a, Option<McpConnection<Wire>>>, McpError> {
        let until = Instant::now() + ANSWER_WITHIN;
        loop {
            if self.halt.load(Ordering::Relaxed) {
                return Err(given_up(name));
            }
            match line.try_lock() {
                Ok(line) => return Ok(line),
                Err(TryLockError::Poisoned(line)) => {
                    // A call that died part-way left it in no known state.
                    let mut line = line.into_inner();
                    *line = None;
                    return Ok(line);
                }
                Err(TryLockError::WouldBlock) if Instant::now() < until => {
                    std::thread::sleep(LOOK_EVERY);
                }
                Err(TryLockError::WouldBlock) => {
                    return Err(McpError::Transport(format!(
                        "{name} is still busy with an earlier call"
                    )));
                }
            }
        }
    }
}

/// `error` without the address of a remote `server`: it is told to the
/// model and written to the log, and a key is often part of an address.
fn hidden(error: McpError, server: &McpServer) -> McpError {
    match error {
        McpError::Transport(message) if server.kind == McpServer::REMOTE => {
            McpError::Transport(without_address(&message, server.url.trim()))
        }
        other => other,
    }
}

/// `text` with `url`, and every part of it long enough to be a key, taken
/// out: a server's own error page often repeats the path it was asked for.
fn without_address(text: &str, url: &str) -> String {
    const HIDDEN: &str = "(address hidden)";
    /// Shorter parts are words such as `mcp` or `sse`.
    const KEY: usize = 8;
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host_ends = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (host, path) = rest.split_at(host_ends);
    let site = &url[..url.len() - path.len()];
    let mut parts = vec![url, site, rest, host];
    if path.len() > 1 {
        parts.push(path);
    }
    parts.extend(
        rest.split(|letter: char| !(letter.is_alphanumeric() || "-_.~+".contains(letter)))
            .filter(|part| part.len() >= KEY),
    );
    // The longest first, so no part of one is left behind.
    parts.retain(|part| !part.is_empty());
    parts.sort_by_key(|part| std::cmp::Reverse(part.len()));
    parts
        .iter()
        .fold(text.to_owned(), |text, part| text.replace(part, HIDDEN))
}

fn given_up(name: &str) -> McpError {
    McpError::Transport(format!("the call to {name} was stopped"))
}

/// Whether `a` and `b` reach the same server the same way.
fn same_place(a: &McpServer, b: &McpServer) -> bool {
    a.kind == b.kind && a.command == b.command && a.args == b.args && a.url == b.url
}

/// One server's bytes.
pub enum Wire {
    Process(Process),
    Remote(Remote),
}

impl Wire {
    fn start(server: &McpServer, program: &Program) -> Result<Self, McpError> {
        if server.kind == McpServer::REMOTE {
            return Remote::new(&server.url).map(Wire::Remote);
        }
        Process::start(&server.command, &server.args, program).map(Wire::Process)
    }

    /// Give up the call made next once `halt` is set.
    fn halt_on(&mut self, halt: &Arc<AtomicBool>) {
        let kept = match self {
            Self::Process(process) => &mut process.halt,
            Self::Remote(remote) => &mut remote.halt,
        };
        *kept = Arc::clone(halt);
    }

    /// Whether the connection can no longer be used.
    fn broken(&mut self) -> bool {
        match self {
            Self::Process(process) => process.broken(),
            Self::Remote(remote) => remote.broken,
        }
    }
}

impl McpWire for Wire {
    fn send(&mut self, message: &str) -> Result<(), McpError> {
        match self {
            Self::Process(process) => process.send(message),
            Self::Remote(remote) => remote.send(message),
        }
    }

    fn receive(&mut self, within: Duration) -> Result<String, McpError> {
        match self {
            Self::Process(process) => process.receive(within),
            Self::Remote(remote) => remote.receive(),
        }
    }
}

/// The endings of a program a command line on Windows starts without being
/// told the ending, in the order it looks for them.
#[cfg(any(windows, test))]
const PROGRAM_ENDINGS: [&str; 3] = ["exe", "bat", "cmd"];

/// The file `command` names on Windows, looked for as a command line there
/// does: beside the folder it gives, or in each of `folders` in turn, by its
/// own name with each of [`PROGRAM_ENDINGS`]. [`Command`] by itself adds only
/// `.exe`, and `npx`, like most of what npm installs, is `npx.cmd`.
/// `None` leaves the name to [`Command`]: one that has its ending already,
/// or one that is not found.
///
/// Only the file is chosen here. [`Command`] sees that it is a script and
/// quotes the arguments for it, or refuses those that cannot be quoted.
#[cfg(any(windows, test))]
fn program_file(
    command: &str,
    folders: impl IntoIterator<Item = PathBuf>,
    is_file: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let has_ending = Path::new(command).extension().is_some_and(|ending| {
        PROGRAM_ENDINGS
            .iter()
            .any(|known| ending.eq_ignore_ascii_case(known))
    });
    if has_ending {
        return None;
    }
    let in_folder = |place: &Path| {
        PROGRAM_ENDINGS.iter().find_map(|ending| {
            let mut file = place.as_os_str().to_owned();
            file.push(".");
            file.push(ending);
            let file = PathBuf::from(file);
            is_file(&file).then_some(file)
        })
    };
    if command.contains(['/', '\\', ':']) {
        return in_folder(Path::new(command));
    }
    // A folder that is not absolute would depend on where Cutlass was
    // started from.
    folders
        .into_iter()
        .filter(|folder| folder.is_absolute())
        .find_map(|folder| in_folder(&folder.join(command)))
}

/// A server program, one JSON message a line each way.
pub struct Process {
    program: Program,
    stdin: ChildStdin,
    lines: Receiver<String>,
    name: String,
    closed: bool,
    halt: Arc<AtomicBool>,
}

impl Process {
    fn start(command: &str, args: &[String], program: &Program) -> Result<Self, McpError> {
        if command.trim().is_empty() {
            return Err(McpError::Transport(
                "the server has no program to start; name one in Settings › Assistant".to_owned(),
            ));
        }
        #[cfg(windows)]
        let mut launch = {
            let folders = std::env::var_os("PATH").unwrap_or_default();
            program_file(
                command.trim(),
                std::env::split_paths(&folders),
                Path::is_file,
            )
            .map_or_else(|| Command::new(command.trim()), Command::new)
        };
        #[cfg(not(windows))]
        let mut launch = Command::new(command.trim());
        launch
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // The editor has no console to share, so a server would open a
            // console window of its own.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            launch.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = launch
            .spawn()
            .map_err(|error| McpError::Transport(format!("{command} did not start: {error}")))?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            return Err(McpError::Transport(format!(
                "{command} started without its pipes"
            )));
        };
        let (sender, lines) = mpsc::channel();
        let reader = std::thread::Builder::new()
            .name("mcp-server".to_owned())
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if sender.send(line).is_err() {
                        break;
                    }
                }
            });
        if let Err(error) = reader {
            let _ = child.kill();
            return Err(McpError::Transport(format!(
                "could not read {command}: {error}"
            )));
        }
        if !program.hold(child) {
            return Err(given_up(command));
        }
        Ok(Self {
            program: program.clone(),
            stdin,
            lines,
            name: command.to_owned(),
            closed: false,
            halt: Arc::default(),
        })
    }

    fn send(&mut self, message: &str) -> Result<(), McpError> {
        let written = self
            .stdin
            .write_all(message.as_bytes())
            .and_then(|()| self.stdin.write_all(b"\n"))
            .and_then(|()| self.stdin.flush());
        written.map_err(|error| {
            self.closed = true;
            McpError::Transport(format!("{} stopped listening: {error}", self.name))
        })
    }

    /// The server's next line, waited for no longer than `within`, which
    /// is what is left of the time it has to answer the request.
    fn receive(&mut self, within: Duration) -> Result<String, McpError> {
        let until = Instant::now() + within.min(ANSWER_WITHIN);
        loop {
            // The answer to a call given up may still come; it is passed
            // over when the next call reads, so the server stays up.
            if self.halt.load(Ordering::Relaxed) {
                return Err(given_up(&self.name));
            }
            let left = until.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left.min(LOOK_EVERY)) {
                Ok(line) => return Ok(line),
                Err(RecvTimeoutError::Timeout) if left > LOOK_EVERY => {}
                Err(RecvTimeoutError::Timeout) => {
                    self.closed = true;
                    return Err(McpError::Transport(format!(
                        "{} did not answer within {} seconds",
                        self.name,
                        ANSWER_WITHIN.as_secs()
                    )));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.closed = true;
                    return Err(McpError::Transport(format!("{} closed", self.name)));
                }
            }
        }
    }

    fn broken(&mut self) -> bool {
        self.closed || !self.program.running()
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.program.stop();
    }
}

/// A server at a URL: each message is a POST, and the answers come back in
/// its body as JSON or as server-sent events.
pub struct Remote {
    http: cutlass_download::Http,
    url: String,
    session: Option<String>,
    answers: VecDeque<String>,
    broken: bool,
    halt: Arc<AtomicBool>,
}

impl Remote {
    fn new(url: &str) -> Result<Self, McpError> {
        let url = url.trim();
        // Tool arguments go to this address: over https, or in the clear
        // only to this machine.
        if !(url.starts_with("https://") || on_this_machine(url)) {
            return Err(McpError::Transport(
                "the server's address must start with https:// (or http:// for one on this \
                 machine)"
                    .to_owned(),
            ));
        }
        Ok(Self {
            http: cutlass_download::Http::patient(ANSWER_WITHIN),
            url: url.to_owned(),
            session: None,
            answers: VecDeque::new(),
            broken: false,
            halt: Arc::default(),
        })
    }

    fn send(&mut self, message: &str) -> Result<(), McpError> {
        if self.halt.load(Ordering::Relaxed) {
            return Err(given_up("the server"));
        }
        let mut headers = vec![
            ("Content-Type", "application/json"),
            ("Accept", "application/json, text/event-stream"),
            ("MCP-Protocol-Version", cutlass_agent::MCP_PROTOCOL_VERSION),
        ];
        let session = self.session.clone();
        if let Some(session) = &session {
            headers.push(("Mcp-Session-Id", session));
        }
        let posted = self
            .http
            .post(&self.url, &headers, message)
            .map_err(|error| {
                self.broken = true;
                McpError::Transport(error)
            })?;
        if let Some(session) = posted.header("mcp-session-id") {
            self.session = Some(session.to_owned());
        }
        if !(200..300).contains(&posted.status) {
            if posted.status == 404 && self.session.is_some() {
                // The server forgot the session; start over next time.
                self.broken = true;
            }
            return Err(McpError::Transport(format!(
                "the server answered {}: {}",
                posted.status,
                // Hidden before it is cut, or the cut could leave half a key.
                without_address(
                    &posted.body.chars().take(4_000).collect::<String>(),
                    &self.url
                )
                .chars()
                .take(300)
                .collect::<String>()
            )));
        }
        let events = posted
            .header("content-type")
            .is_some_and(|kind| kind.starts_with("text/event-stream"));
        self.answers.extend(messages_in(&posted.body, events));
        Ok(())
    }

    fn receive(&mut self) -> Result<String, McpError> {
        self.answers
            .pop_front()
            .ok_or_else(|| McpError::Transport("the server sent no answer".to_owned()))
    }
}

/// Whether `url` is plain http to a loopback address. Its host and port
/// must be written plainly: a name and password before an `@`, as in
/// `http://localhost:1@example.com`, make the host something other than what
/// the address begins with.
fn on_this_machine(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    // An IPv6 address is in brackets.
    let split = match authority.strip_prefix('[') {
        Some(bracketed) => bracketed.split_once(']'),
        None => Some(authority.split_at(authority.find(':').unwrap_or(authority.len()))),
    };
    let Some((host, port)) = split else {
        return false;
    };
    let plain_port = port.is_empty()
        || port
            .strip_prefix(':')
            .is_some_and(|port| port.bytes().all(|byte| byte.is_ascii_digit()));
    plain_port
        && (host == "localhost"
            || host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| address.is_loopback()))
}

/// The JSON-RPC messages in a reply body: one object, a batch, or the
/// `data:` lines of server-sent events.
fn messages_in(body: &str, events: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |text: &str| match serde_json::from_str::<serde_json::Value>(text) {
        Ok(serde_json::Value::Array(batch)) => {
            out.extend(batch.iter().map(serde_json::Value::to_string));
        }
        Ok(message) => out.push(message.to_string()),
        Err(_) => {}
    };
    if events {
        let mut data = String::new();
        for line in body.lines().chain(std::iter::once("")) {
            if let Some(rest) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(rest.trim_start());
            } else if line.trim().is_empty() && !data.is_empty() {
                push(&data);
                data.clear();
            }
        }
    } else if !body.trim().is_empty() {
        push(body);
    }
    out
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::sync::Arc;
    #[cfg(unix)]
    use std::sync::atomic::{AtomicBool, Ordering};
    #[cfg(unix)]
    use std::time::{Duration, Instant};

    use cutlass_agent::McpTransport;
    use cutlass_settings::{McpServer, Settings};

    use super::{McpServers, messages_in};

    /// A stdio MCP server in a few lines of shell: it answers initialize,
    /// tools/list and one tool by the id it was sent.
    const SERVER: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"name":"slow"'*) ;;
    *'"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{}}}\n' "$id" ;;
    *'"tools/list"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"Say it back","inputSchema":{"type":"object"}}]}}\n' "$id" ;;
    *'"tools/call"'*) printf 'a log line\n{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"echo: ok"}]}}\n' "$id" ;;
  esac
done
"#;

    fn settings(command: &str) -> Settings {
        let mut settings = Settings::default();
        settings.mcp_servers.push(McpServer {
            name: "local".to_owned(),
            enabled: true,
            command: command.to_owned(),
            args: vec!["-c".to_owned(), SERVER.to_owned()],
            ..McpServer::default()
        });
        settings
    }

    #[cfg(unix)]
    #[test]
    fn a_local_server_is_started_once_listed_and_called() {
        use cutlass_agent::McpClient;

        let settings = settings("/bin/sh");
        let mut servers = McpServers::default();
        servers.configure(&settings.mcp_servers);
        let mut client = McpClient::new(servers);
        let tools = client.call(&settings, "local", "tools/list", "").unwrap();
        assert!(tools.starts_with("echo: Say it back"), "{tools}");
        let said = client
            .call(&settings, "local", "echo", r#"{"text":"hi"}"#)
            .unwrap();
        assert_eq!(said, "echo: ok");
        assert_eq!(client.transport().running(), ["local"]);
        // Changing how it starts stops it.
        let mut moved = settings.clone();
        moved.mcp_servers[0].args.push("again".to_owned());
        client.transport_mut().configure(&moved.mcp_servers);
        assert!(client.transport().running().is_empty());
    }

    /// The lookup Windows needs, over folders that are not on this machine.
    #[test]
    fn a_bare_name_finds_the_script_npm_installs() {
        use std::path::{Path, PathBuf};

        let root = Path::new(if cfg!(windows) { "C:\\" } else { "/" });
        let [tools, node, late] = ["tools", "node", "late"].map(|name| root.join(name));
        let files = [
            // npm puts a shell script with no ending beside the other.
            node.join("npx"),
            node.join("npx.cmd"),
            node.join("node.exe"),
            node.join("node.cmd"),
            late.join("npx.exe"),
            PathBuf::from("near").join("npx.cmd"),
            late.join("tool-1.2.cmd"),
        ];
        let find = |command: &str| {
            super::program_file(
                command,
                [
                    PathBuf::new(),
                    PathBuf::from("near"),
                    tools.clone(),
                    node.clone(),
                    late.clone(),
                ],
                |file| files.iter().any(|there| there == file),
            )
        };
        // The first folder that has it wins, and an .exe wins inside one.
        assert_eq!(find("npx"), Some(node.join("npx.cmd")));
        assert_eq!(find("node"), Some(node.join("node.exe")));
        // A dot in a name is not an ending.
        assert_eq!(find("tool-1.2"), Some(late.join("tool-1.2.cmd")));
        // A name with its ending, or not there, is left as it was typed.
        assert_eq!(find("npx.cmd"), None);
        assert_eq!(find("NODE.EXE"), None);
        assert_eq!(find("missing"), None);
        // A path is looked for at its own place only.
        let typed = node.join("npx");
        assert_eq!(find(typed.to_str().unwrap()), Some(node.join("npx.cmd")));
        let typed = tools.join("npx");
        assert_eq!(find(typed.to_str().unwrap()), None);
    }

    /// On a real Windows the script is started by its bare name, and gets
    /// arguments with a space and signs a command line acts on whole.
    #[cfg(windows)]
    #[test]
    fn a_script_is_started_with_its_arguments_whole() {
        let folder = std::env::temp_dir().join(format!("cutlass mcp {}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let script = folder.join("say.cmd");
        std::fs::write(&script, "@echo off\r\necho %1 %2\r\n").unwrap();
        let typed = folder.join("say");
        let args = ["two words".to_owned(), "a&b %PATH%".to_owned()];
        let mut process =
            super::Process::start(typed.to_str().unwrap(), &args, &super::Program::default())
                .unwrap();
        let line = process.receive(std::time::Duration::from_secs(30)).unwrap();
        drop(process);
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(line, r#""two words" "a&b %PATH%""#);
    }

    /// Call the tool that never answers from another thread, and hand
    /// back that thread once the server has the call.
    #[cfg(unix)]
    fn hang(
        servers: &McpServers,
        halt: &Arc<AtomicBool>,
    ) -> std::thread::JoinHandle<Result<String, cutlass_agent::McpError>> {
        let mut reach = servers.reach(Arc::clone(halt));
        let call = std::thread::spawn(move || reach.call("local", "slow", ""));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!call.is_finished(), "the slow call answered");
        assert_eq!(servers.running(), ["local"]);
        call
    }

    #[cfg(unix)]
    #[test]
    fn a_call_given_up_ends_at_once_and_leaves_the_server_up() {
        let settings = settings("/bin/sh");
        let mut servers = McpServers::default();
        servers.configure(&settings.mcp_servers);
        assert_eq!(servers.call("local", "echo", "").unwrap(), "echo: ok");
        let halt = Arc::new(AtomicBool::new(false));
        let call = hang(&servers, &halt);
        // One that waits its turn behind it is given up as fast.
        let waiting = Arc::new(AtomicBool::new(false));
        let mut behind = servers.reach(Arc::clone(&waiting));
        let behind = std::thread::spawn(move || behind.call("local", "echo", ""));
        let asked = Instant::now();
        waiting.store(true, Ordering::Relaxed);
        assert!(behind.join().unwrap().is_err());
        halt.store(true, Ordering::Relaxed);
        let error = call.join().unwrap().unwrap_err();
        assert!(error.to_string().contains("was stopped"), "{error}");
        assert!(asked.elapsed() < Duration::from_secs(5));
        assert_eq!(servers.running(), ["local"]);
        assert_eq!(servers.call("local", "echo", "").unwrap(), "echo: ok");
    }

    #[cfg(unix)]
    #[test]
    fn a_server_that_goes_away_ends_the_call_waiting_on_it() {
        let settings = settings("/bin/sh");
        let mut servers = McpServers::default();
        servers.configure(&settings.mcp_servers);
        let halt = Arc::default();
        let call = hang(&servers, &halt);
        let mut held = servers.reach(Arc::clone(&halt));
        let asked = Instant::now();
        servers.configure(&[]);
        assert!(asked.elapsed() < Duration::from_secs(5), "it waited");
        assert!(call.join().unwrap().is_err());
        assert!(asked.elapsed() < Duration::from_secs(5));
        // A call that had not started its program yet starts none.
        assert!(held.call("local", "echo", "").is_err());
        assert!(servers.running().is_empty());
    }

    #[test]
    fn a_program_that_is_not_there_is_an_error() {
        let settings = settings("/no/such/program");
        let mut servers = McpServers::default();
        servers.configure(&settings.mcp_servers);
        let error = servers.call("local", "tools/list", "").unwrap_err();
        assert!(error.to_string().contains("did not start"), "{error}");
        assert!(servers.call("other", "tools/list", "").is_err());
    }

    #[test]
    fn a_remote_server_is_reached_over_https_or_on_this_machine_only() {
        let mut settings = Settings::default();
        for (name, url) in [
            ("clear", "http://example.com/mcp"),
            ("spoof", "http://localhost.example.com/mcp"),
            ("password", "http://localhost:1@example.invalid/mcp"),
            ("file", "ftp://example.com/mcp"),
        ] {
            settings.mcp_servers.push(McpServer {
                name: name.to_owned(),
                enabled: true,
                kind: McpServer::REMOTE.to_owned(),
                url: url.to_owned(),
                ..McpServer::default()
            });
        }
        let mut servers = McpServers::default();
        servers.configure(&settings.mcp_servers);
        for name in ["clear", "spoof", "password", "file"] {
            let error = servers.call(name, "tools/list", "").unwrap_err();
            assert!(error.to_string().contains("https://"), "{name}: {error}");
        }
        for (url, local) in [
            ("http://127.0.0.1:8080/mcp", true),
            ("http://localhost/mcp", true),
            ("http://[::1]:9000/mcp", true),
            ("http://127.0.0.1", true),
            ("http://localhost:8080?key=a@b", true),
            ("http://10.0.0.5/mcp", false),
            ("http://localhost@example.com/mcp", false),
            ("http://127.0.0.1:80@example.com:80/mcp", false),
            ("http://[::1]@example.com/mcp", false),
            ("http://[::1].example.com/mcp", false),
            ("http://[::1", false),
            ("http://localhost:1\\@example.com/mcp", false),
            ("http://:80/mcp", false),
            ("https://127.0.0.1/mcp", false),
        ] {
            assert_eq!(super::on_this_machine(url), local, "{url}");
        }
    }

    /// Answer each request on a loopback port with `reply` in turn, then
    /// close, and return the port.
    fn answering(replies: Vec<String>) -> u16 {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for reply in replies {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.read(&mut [0_u8; 4096]);
                let _ = stream.write_all(reply.as_bytes());
                // Take the rest of the request until the caller closes.
                // Closing with part of it unread resets the connection, and
                // the caller is then told of the reset and not the reply.
                let _ = stream.shutdown(std::net::Shutdown::Write);
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                while stream.read(&mut [0_u8; 4096]).is_ok_and(|read| read > 0) {}
            }
        });
        port
    }

    #[test]
    fn a_failed_call_never_tells_the_servers_address() {
        const KEY: &str = "sk-SECRET-9f3a";
        let reply = |status: &str, body: &str| {
            format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        };
        let page = format!("Cannot POST /{KEY}/mcp?api_key={KEY} ({KEY})");
        // The key lies across the 300 characters an error keeps.
        let cut = format!("{}{KEY}", "x".repeat(293));
        for (what, replies, says) in [
            ("nothing listens", None, "refused"),
            (
                "a refusal",
                Some(reply("401 Unauthorized", &page)),
                "answered 401",
            ),
            (
                "a long page",
                Some(reply("404 Not Found", &cut)),
                "answered 404",
            ),
            ("no answer", Some(reply("200 OK", "")), "sent no answer"),
            (
                "an error from the server",
                Some(reply(
                    "200 OK",
                    &format!(
                        r#"{{"jsonrpc":"2.0","id":1,"error":{{"code":-1,"message":"bad key {KEY}"}}}}"#
                    ),
                )),
                "bad key",
            ),
        ] {
            let port = replies.map_or(1, |reply| answering(vec![reply]));
            let mut settings = Settings::default();
            settings.mcp_servers.push(McpServer {
                name: "far".to_owned(),
                enabled: true,
                kind: McpServer::REMOTE.to_owned(),
                url: format!("http://127.0.0.1:{port}/{KEY}/mcp?api_key={KEY}"),
                ..McpServer::default()
            });
            let mut servers = McpServers::default();
            servers.configure(&settings.mcp_servers);
            let error = servers.call("far", "tools/list", "").unwrap_err();
            let error = error.to_string();
            assert!(error.contains(says), "{what}: {error}");
            assert!(!error.contains("sk-SEC"), "{what}: {error}");
            assert!(!error.contains("127.0.0.1"), "{what}: {error}");
        }
    }

    #[test]
    fn an_address_is_taken_out_whole_and_in_parts() {
        let url = "https://me:hunter2pass@far.example.com/v1/tok_12345678?k=a%2Fbcdefghij";
        for text in [
            url,
            "https://me:hunter2pass@far.example.com",
            "far.example.com",
            "/v1/tok_12345678?k=a%2Fbcdefghij",
            "tok_12345678",
            "hunter2pass",
        ] {
            let out = super::without_address(&format!("<{text}>"), url);
            assert_eq!(out, "<(address hidden)>", "{text}");
        }
        assert_eq!(super::without_address("not found", "https://"), "not found");
        assert_eq!(super::without_address("a/b", "https://a.example/"), "a/b");
    }

    #[test]
    fn answers_come_as_json_a_batch_or_events() {
        assert_eq!(messages_in(r#"{"id":1}"#, false), [r#"{"id":1}"#]);
        assert_eq!(messages_in(r#"[{"id":1},{"id":2}]"#, false).len(), 2);
        let events = "event: message\ndata: {\"id\":1}\n\n: comment\ndata: {\"id\":\ndata: 2}\n";
        assert_eq!(messages_in(events, true), [r#"{"id":1}"#, r#"{"id":2}"#]);
        assert!(messages_in("", false).is_empty());
    }
}
