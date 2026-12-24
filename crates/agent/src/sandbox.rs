//! Local and online code runners take source and JSON and do not open the project folder.

use std::ffi::OsString;
use std::fmt;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use cutlass_settings::Settings;

/// Why a sandbox call did not return JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SandboxError {
    /// The input or the runner output is not one JSON value.
    NotJson,
    /// The source names a network address.
    Network,
    /// The source or the input names the home directory.
    Home,
    /// The source or the input names the project folder.
    ProjectPath,
    /// The source tries to save the project.
    SaveProject,
    /// The source tries to change a shortcut.
    ChangeShortcut,
    /// The source tries to publish a package.
    PublishPackage,
    /// The online runner is off.
    OnlineDisabled,
    /// Both runners are off in settings.
    AllOff,
    /// The online runner is on but has no host to run on yet.
    OnlineUnavailable,
    /// The injected runner failed.
    Executor(String),
}

impl fmt::Display for SandboxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotJson => formatter.write_str(
                "the script's input and its answer must be JSON; end the script with a value such as #{ ok: true }",
            ),
            Self::Network => formatter.write_str(
                "a script has no network, and its source may not hold an address (\"://\")",
            ),
            Self::Home => formatter.write_str(
                "a script reads no files, so the user's home folder may not be named in its source or input",
            ),
            Self::ProjectPath => formatter.write_str(
                "a script reads no files, so the project folder may not be named in its source or input",
            ),
            Self::SaveProject => {
                formatter.write_str("a script cannot save the project; use draft.apply")
            }
            Self::ChangeShortcut => {
                formatter.write_str("a script cannot change a shortcut; use settings.set")
            }
            Self::PublishPackage => formatter.write_str("a script cannot publish a package"),
            Self::OnlineDisabled => formatter.write_str("online sandbox is off"),
            Self::AllOff => formatter.write_str(
                "running code is off; the user can turn on Run code on this computer in Settings › Assistant",
            ),
            Self::OnlineUnavailable => formatter.write_str(
                "the online runner needs a Cutlass account, which is not set up yet, and Run code on this computer is off",
            ),
            Self::Executor(message) => write!(formatter, "executor: {message}"),
        }
    }
}

impl std::error::Error for SandboxError {}

/// Runs source against a JSON input and returns JSON.
pub trait Sandbox {
    /// Run one call and return the runner's JSON text.
    fn run(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError>;
}

/// The injected runner. The sandbox calls it only after the checks pass.
pub trait SandboxExecutor {
    /// Run the source and return JSON text.
    fn execute(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError>;
}

/// Paths the local runner must not see in the source or the input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Project folder text. Empty skips the check.
    pub project_path: String,
    /// Home directory text. Empty skips the check.
    pub home_path: String,
}

/// The local runner compares strings and does not open a socket, a home
/// directory, or the project folder.
#[derive(Debug)]
pub struct LocalSandbox<E> {
    policy: SandboxPolicy,
    executor: E,
}

impl<E> LocalSandbox<E> {
    /// A local runner with the given path checks and injected executor.
    #[must_use]
    pub fn new(policy: SandboxPolicy, executor: E) -> Self {
        Self { policy, executor }
    }

    /// The injected runner.
    #[must_use]
    pub fn executor(&self) -> &E {
        &self.executor
    }

    /// The injected runner, mutable.
    #[must_use]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }
}

impl<E: SandboxExecutor> Sandbox for LocalSandbox<E> {
    fn run(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError> {
        screen(source, input_json, &self.policy)?;
        finish(self.executor.execute(source, input_json))
    }
}

/// The longest answer a script may give, in bytes of JSON. The runner
/// refuses a longer one, and no more than this is read from a runner.
pub(crate) const ANSWER_LIMIT: usize = 8 << 20;

/// What one call to the runner process carries on its stdin.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ScriptCall {
    pub source: String,
    pub input: String,
}

/// Runs each call in a fresh child process: `program` with `args`, an
/// empty environment, and an empty scratch folder as its working folder.
/// The call goes in on stdin as `{"source","input"}`; the child answers
/// `{"ok": <json>}` or `{"error": "<message>"}`. A child still running at
/// `limit` is killed.
#[derive(Clone, Debug)]
pub struct ProcessExecutor {
    program: PathBuf,
    args: Vec<OsString>,
    limit: Duration,
}

impl ProcessExecutor {
    /// A runner that starts `program args…` for each call.
    #[must_use]
    pub fn new(program: PathBuf, args: Vec<OsString>, limit: Duration) -> Self {
        Self {
            program,
            args,
            limit,
        }
    }
}

impl SandboxExecutor for ProcessExecutor {
    fn execute(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError> {
        let scratch =
            scratch_folder(&std::env::temp_dir()).map_err(|error| failed(error.to_string()))?;
        let result = self.run_in(&scratch, source, input_json);
        let _ = std::fs::remove_dir_all(&scratch);
        result
    }
}

/// A new folder in `temp` for one call, open to this user only. Another user
/// can guess its name and be there first in a shared temp folder, and what
/// is already there is never used.
fn scratch_folder(temp: &std::path::Path) -> std::io::Result<PathBuf> {
    #[cfg(unix)]
    let builder = {
        let mut builder = std::fs::DirBuilder::new();
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
    };
    #[cfg(not(unix))]
    let builder = std::fs::DirBuilder::new();
    let mut last = std::io::ErrorKind::AlreadyExists.into();
    for _ in 0..64 {
        let path = temp.join(format!(
            "cutlass-sandbox-{}-{}",
            std::process::id(),
            next_call()
        ));
        match builder.create(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => last = error,
            Err(error) => return Err(error),
        }
    }
    Err(last)
}

fn failed(message: String) -> SandboxError {
    SandboxError::Executor(message)
}

impl ProcessExecutor {
    /// Start the runner in `scratch` and hand it the call. However the
    /// call ends, the child is stopped and waited for before this returns:
    /// one that failed to answer is not left running, or left behind as a
    /// process no one collects.
    fn run_in(
        &self,
        scratch: &std::path::Path,
        source: &str,
        input_json: &str,
    ) -> Result<String, SandboxError> {
        let call = serde_json::to_string(&ScriptCall {
            source: source.to_owned(),
            input: input_json.to_owned(),
        })
        .map_err(|error| failed(error.to_string()))?;
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .env_clear()
            .current_dir(scratch)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| failed(format!("{}: {error}", self.program.display())))?;
        let answer = self.answer_of(&mut child, call);
        if answer.is_err() {
            // Stopping a child that has ended is an error to ignore.
            let _ = child.kill();
            let _ = child.wait();
        }
        answer
    }

    /// Hand `child` the call and wait, no longer than the limit, for its
    /// answer. The limit starts before the call is written, and the call
    /// is written from another thread, so a runner that never reads its
    /// input is stopped at the limit like one that never answers.
    fn answer_of(&self, child: &mut Child, call: String) -> Result<String, SandboxError> {
        let deadline = Instant::now() + self.limit;
        let stdin = child.stdin.take();
        let writer = std::thread::spawn(move || {
            if let Some(mut stdin) = stdin {
                // A runner that ended without reading is found out by its
                // missing answer. Dropping the pipe ends its input.
                let _ = stdin.write_all(call.as_bytes());
            }
        });
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| failed("no stdout".to_owned()))?;
        // No more than the longest answer is read, whatever the runner
        // writes: one byte past it is enough to know it is too long.
        let (read, answer) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let most = ANSWER_LIMIT as u64 + ANSWER_WRAP;
            let took = stdout.take(most + 1).read_to_end(&mut bytes);
            let _ = read.send(took.map(|_| bytes));
        });
        let bytes = loop {
            match answer.recv_timeout(Duration::from_millis(5)) {
                Ok(bytes) => break bytes.map_err(|error| failed(error.to_string()))?,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(failed("the reader stopped".to_owned()));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
            if Instant::now() >= deadline {
                return Err(self.past_limit());
            }
        };
        if bytes.len() as u64 > ANSWER_LIMIT as u64 + ANSWER_WRAP {
            // The caller stops the runner, which may still be writing.
            return Err(failed(format!(
                "the script's answer is larger than {} MB; end the script with less",
                ANSWER_LIMIT >> 20
            )));
        }
        // The answer is whole once the runner has closed its output; it
        // is then given until the limit to end.
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(None) => return Err(self.past_limit()),
                Err(error) => return Err(failed(error.to_string())),
            }
        }
        let _ = writer.join();
        let text =
            String::from_utf8(bytes).map_err(|_| failed("the runner did not answer".to_owned()))?;
        let answer: serde_json::Value = serde_json::from_str(&text)
            .map_err(|_| failed("the runner did not answer".to_owned()))?;
        if let Some(ok) = answer.get("ok") {
            return Ok(ok.to_string());
        }
        Err(failed(
            answer
                .get("error")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("the runner failed")
                .to_owned(),
        ))
    }
}

impl ProcessExecutor {
    fn past_limit(&self) -> SandboxError {
        failed(format!(
            "the script ran past {} s and was stopped",
            self.limit.as_secs_f32()
        ))
    }
}

/// The bytes a runner writes around its answer: `{"ok":` and `}`.
const ANSWER_WRAP: u64 = 7;

/// A different scratch folder for each call in this process.
fn next_call() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The online runner stays off until settings enable it and does not follow
/// the cloud model switch.
#[derive(Debug)]
pub struct OnlineSandbox<E> {
    enabled: bool,
    /// Empty paths. This runner is not given a project folder or a home directory.
    policy: SandboxPolicy,
    executor: E,
}

impl<E> OnlineSandbox<E> {
    /// Build an online runner from the sandbox switch.
    #[must_use]
    pub fn from_settings(settings: &Settings, executor: E) -> Self {
        Self {
            enabled: settings.sandbox.online,
            policy: SandboxPolicy {
                project_path: String::new(),
                home_path: String::new(),
            },
            executor,
        }
    }

    /// Whether the online runner may run.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl<E: SandboxExecutor> Sandbox for OnlineSandbox<E> {
    fn run(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError> {
        if !self.enabled {
            return Err(SandboxError::OnlineDisabled);
        }
        screen(source, input_json, &self.policy)?;
        finish(self.executor.execute(source, input_json))
    }
}

/// Which runner a call asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandboxRoute {
    /// The local runner.
    Local,
    /// The online runner.
    Online,
}

/// Return the runner the call asked for.
#[must_use]
/// The runner the settings choose: the local one while Run code on this
/// computer is on, else the online one, which has no host until accounts
/// exist, so its calls are refused; with both off, every call is refused.
#[derive(Debug)]
pub struct Switched<L> {
    local: L,
    local_on: bool,
    online_on: bool,
}

impl<L> Switched<L> {
    /// `local` behind the switches in `settings`.
    pub fn from_settings(settings: &Settings, local: L) -> Self {
        Self {
            local,
            local_on: settings.sandbox.local,
            online_on: settings.sandbox.online,
        }
    }
}

impl<L: Sandbox> Sandbox for Switched<L> {
    fn run(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError> {
        if self.local_on {
            self.local.run(source, input_json)
        } else if self.online_on {
            Err(SandboxError::OnlineUnavailable)
        } else {
            Err(SandboxError::AllOff)
        }
    }
}

pub fn route_for(settings: &Settings, requested: SandboxRoute) -> SandboxRoute {
    match (requested, settings.model.cloud, settings.sandbox.online) {
        (SandboxRoute::Local, _, _) => SandboxRoute::Local,
        (SandboxRoute::Online, _, _) => SandboxRoute::Online,
    }
}

fn finish(result: Result<String, SandboxError>) -> Result<String, SandboxError> {
    let output = result?;
    if is_json(&output) {
        Ok(output)
    } else {
        Err(SandboxError::NotJson)
    }
}

fn screen(source: &str, input_json: &str, policy: &SandboxPolicy) -> Result<(), SandboxError> {
    if !is_json(input_json) {
        return Err(SandboxError::NotJson);
    }
    if path_hit(&policy.project_path, source, input_json) {
        return Err(SandboxError::ProjectPath);
    }
    if path_hit(&policy.home_path, source, input_json) {
        return Err(SandboxError::Home);
    }
    if source.contains("://") {
        return Err(SandboxError::Network);
    }
    if source.contains("save_project") {
        return Err(SandboxError::SaveProject);
    }
    if source.contains("change_shortcut") {
        return Err(SandboxError::ChangeShortcut);
    }
    if source.contains("publish_package") {
        return Err(SandboxError::PublishPackage);
    }
    Ok(())
}

/// A path named as is, or as JSON writes it (a Windows path's backslashes
/// are doubled inside a JSON string).
fn path_hit(path: &str, source: &str, input_json: &str) -> bool {
    if path.is_empty() {
        return false;
    }
    let quoted = serde_json::to_string(path).unwrap_or_default();
    let escaped = quoted.trim_matches('"');
    [path, escaped]
        .iter()
        .any(|form| source.contains(form) || input_json.contains(form))
}

const MAX_JSON_DEPTH: u32 = 64;

fn is_json(input: &str) -> bool {
    let mut scan = Scan {
        bytes: input.as_bytes(),
        index: 0,
    };
    if !scan.value(0) {
        return false;
    }
    scan.skip_ws();
    scan.index == scan.bytes.len()
}

struct Scan<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl Scan<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.index += 1;
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.bump();
        }
    }

    fn value(&mut self, depth: u32) -> bool {
        if depth >= MAX_JSON_DEPTH {
            return false;
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string(),
            Some(b't') => self.literal(b"true"),
            Some(b'f') => self.literal(b"false"),
            Some(b'n') => self.literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => false,
        }
    }

    fn object(&mut self, depth: u32) -> bool {
        if self.bump() != Some(b'{') {
            return false;
        }
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return true;
        }
        loop {
            self.skip_ws();
            if !self.string() {
                return false;
            }
            self.skip_ws();
            if self.bump() != Some(b':') {
                return false;
            }
            if !self.value(depth + 1) {
                return false;
            }
            self.skip_ws();
            match self.bump() {
                Some(b'}') => return true,
                Some(b',') => {}
                _ => return false,
            }
        }
    }

    fn array(&mut self, depth: u32) -> bool {
        if self.bump() != Some(b'[') {
            return false;
        }
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump();
            return true;
        }
        loop {
            if !self.value(depth + 1) {
                return false;
            }
            self.skip_ws();
            match self.bump() {
                Some(b']') => return true,
                Some(b',') => {}
                _ => return false,
            }
        }
    }

    fn string(&mut self) -> bool {
        if self.bump() != Some(b'"') {
            return false;
        }
        loop {
            match self.bump() {
                None => return false,
                Some(b'"') => return true,
                Some(b'\\') => {
                    if !self.escape() {
                        return false;
                    }
                }
                Some(byte) if byte < 0x20 => return false,
                Some(_) => {}
            }
        }
    }

    fn escape(&mut self) -> bool {
        match self.bump() {
            Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => true,
            Some(b'u') => {
                (0..4).all(|_| matches!(self.bump(), Some(byte) if byte.is_ascii_hexdigit()))
            }
            _ => false,
        }
    }

    fn number(&mut self) -> bool {
        if self.peek() == Some(b'-') {
            self.bump();
        }
        match self.bump() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.bump();
                }
            }
            _ => return false,
        }
        if self.peek() == Some(b'.') {
            self.bump();
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return false;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return false;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        true
    }

    fn literal(&mut self, expected: &[u8]) -> bool {
        expected.iter().all(|byte| self.bump() == Some(*byte))
    }
}

#[cfg(test)]
mod tests {
    use cutlass_settings::Settings;

    use super::{
        LocalSandbox, OnlineSandbox, Sandbox, SandboxError, SandboxExecutor, SandboxPolicy,
        SandboxRoute, route_for,
    };

    #[cfg(unix)]
    #[test]
    fn a_scripts_folder_is_new_and_open_to_this_user_only() {
        use std::os::unix::fs::PermissionsExt;

        use super::scratch_folder;

        let temp =
            std::env::temp_dir().join(format!("cutlass-scratch-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        std::fs::create_dir_all(&temp).unwrap();
        let first = scratch_folder(&temp).unwrap();
        let mode = std::fs::metadata(&first).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0);
        // Someone else is already at the next names.
        let name = first.file_name().unwrap().to_str().unwrap();
        let (stem, number) = name.rsplit_once('-').unwrap();
        let number: u64 = number.parse().unwrap();
        for next in number + 1..number + 9 {
            std::fs::create_dir(temp.join(format!("{stem}-{next}"))).unwrap();
        }
        let second = scratch_folder(&temp).unwrap();
        let taken = second.file_name().unwrap().to_str().unwrap();
        let taken: u64 = taken.rsplit_once('-').unwrap().1.parse().unwrap();
        assert!(taken > number + 8);
        std::fs::remove_dir_all(&temp).unwrap();
    }

    struct Counting {
        calls: u32,
        output: Option<String>,
    }

    impl SandboxExecutor for Counting {
        fn execute(&mut self, _source: &str, input_json: &str) -> Result<String, SandboxError> {
            self.calls += 1;
            Ok(match &self.output {
                Some(output) => output.clone(),
                None => input_json.to_owned(),
            })
        }
    }

    fn policy() -> SandboxPolicy {
        SandboxPolicy {
            project_path: "/tmp/project".to_owned(),
            home_path: "/Users/someone".to_owned(),
        }
    }

    fn local_sandbox() -> LocalSandbox<Counting> {
        LocalSandbox::new(
            policy(),
            Counting {
                calls: 0,
                output: None,
            },
        )
    }

    #[test]
    fn local_runner_returns_json() {
        let mut sandbox = local_sandbox();
        let input = "{\"gaps\":[]}";
        let output = sandbox.run("gaps", input).unwrap();
        assert_eq!(output, input);
        assert_eq!(sandbox.executor().calls, 1);

        for input in [
            "{}",
            "[]",
            "null",
            "true",
            "false",
            "0",
            "-2.5",
            "\"hi\"",
            "  {\"gaps\":[]}  ",
            "\"say \\\"hi\\\"\"",
        ] {
            let mut sandbox = local_sandbox();
            assert_eq!(sandbox.run("gaps", input).unwrap(), input);
            assert_eq!(sandbox.executor().calls, 1);
        }
    }

    #[test]
    fn local_runner_rejects_non_json() {
        for input in [
            "",
            " ",
            "nope",
            "'hi'",
            "{",
            "{\"a\":1} trailing",
            "01",
            "+1",
            "[1,]",
            "/tmp/project",
        ] {
            let mut sandbox = local_sandbox();
            let error = sandbox.run("gaps", input).unwrap_err();
            assert_eq!(error, SandboxError::NotJson);
            assert!(error.to_string().contains("must be JSON"), "{error}");
            assert_eq!(sandbox.executor().calls, 0);
        }

        let mut sandbox = LocalSandbox::new(
            policy(),
            Counting {
                calls: 0,
                output: Some("not-json".to_owned()),
            },
        );
        let error = sandbox.run("gaps", "{}").unwrap_err();
        assert_eq!(error, SandboxError::NotJson);
        assert_eq!(sandbox.executor().calls, 1);
        assert_eq!(
            SandboxError::Executor("down".to_owned()).to_string(),
            "executor: down"
        );
    }

    #[test]
    fn local_runner_rejects_network() {
        let mut sandbox = local_sandbox();
        let error = sandbox.run("fetch https://example.com", "{}").unwrap_err();
        assert_eq!(error, SandboxError::Network);
        assert!(error.to_string().contains("no network"), "{error}");
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn local_runner_rejects_home() {
        let mut sandbox = local_sandbox();
        let error = sandbox.run("read /Users/someone/note", "{}").unwrap_err();
        assert_eq!(error, SandboxError::Home);
        assert!(error.to_string().contains("home folder"), "{error}");
        assert_eq!(sandbox.executor().calls, 0);

        let error = sandbox
            .run("https://example.com/Users/someone", "{}")
            .unwrap_err();
        assert_eq!(error, SandboxError::Home);

        let error = sandbox
            .run("gaps", "{\"home\":\"/Users/someone\"}")
            .unwrap_err();
        assert_eq!(error, SandboxError::Home);
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn local_runner_rejects_project_path() {
        let mut sandbox = local_sandbox();
        let error = sandbox.run("read /tmp/project/draft", "{}").unwrap_err();
        assert_eq!(error, SandboxError::ProjectPath);
        assert!(error.to_string().contains("project folder"), "{error}");
        assert_eq!(sandbox.executor().calls, 0);

        let error = sandbox
            .run("https://example.com/tmp/project", "{}")
            .unwrap_err();
        assert_eq!(error, SandboxError::ProjectPath);

        let error = sandbox
            .run("gaps", "{\"path\":\"/tmp/project\"}")
            .unwrap_err();
        assert_eq!(error, SandboxError::ProjectPath);
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn local_runner_cannot_save_the_project() {
        let mut sandbox = local_sandbox();
        let error = sandbox.run("save_project()", "{}").unwrap_err();
        assert_eq!(error, SandboxError::SaveProject);
        assert!(
            error.to_string().contains("cannot save the project"),
            "{error}"
        );
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn local_runner_cannot_change_a_shortcut() {
        let mut sandbox = local_sandbox();
        let error = sandbox.run("change_shortcut()", "{}").unwrap_err();
        assert_eq!(error, SandboxError::ChangeShortcut);
        assert!(
            error.to_string().contains("cannot change a shortcut"),
            "{error}"
        );
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn local_runner_cannot_publish_a_package() {
        let mut sandbox = local_sandbox();
        let error = sandbox.run("publish_package()", "{}").unwrap_err();
        assert_eq!(error, SandboxError::PublishPackage);
        assert!(
            error.to_string().contains("cannot publish a package"),
            "{error}"
        );
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn denied_call_does_not_reach_the_executor() {
        let mut sandbox = local_sandbox();
        let denied = [
            ("gaps", "nope"),
            ("use https://example.com", "{}"),
            ("read /Users/someone/note", "{}"),
            ("read /tmp/project/draft", "{}"),
            ("save_project()", "{}"),
            ("change_shortcut()", "{}"),
            ("publish_package()", "{}"),
        ];
        for (source, input) in denied {
            assert!(sandbox.run(source, input).is_err());
        }
        assert_eq!(sandbox.executor().calls, 0);
    }

    #[test]
    fn online_runner_stays_off_until_enabled() {
        let mut online = OnlineSandbox::from_settings(
            &Settings::default(),
            Counting {
                calls: 0,
                output: None,
            },
        );
        assert!(!online.is_enabled());
        let error = online.run("save_project()", "not-json").unwrap_err();
        assert_eq!(error, SandboxError::OnlineDisabled);
        assert_eq!(error.to_string(), "online sandbox is off");
        assert_eq!(online.executor.calls, 0);
    }

    #[test]
    fn online_runner_does_not_follow_the_cloud_model_switch() {
        let mut settings = Settings::default();
        settings.model.cloud = true;
        settings.sandbox.online = false;
        let mut online = OnlineSandbox::from_settings(
            &settings,
            Counting {
                calls: 0,
                output: None,
            },
        );
        assert!(!online.is_enabled());
        let error = online.run("return input", "{}").unwrap_err();
        assert_eq!(error, SandboxError::OnlineDisabled);
        assert_eq!(online.executor.calls, 0);
    }

    #[test]
    fn enabled_online_runner_uses_the_injected_executor() {
        let mut settings = Settings::default();
        settings.sandbox.online = true;
        settings.model.cloud = false;
        let mut online = OnlineSandbox::from_settings(
            &settings,
            Counting {
                calls: 0,
                output: None,
            },
        );
        assert!(online.is_enabled());
        assert_eq!(online.run("return input", "{}").unwrap(), "{}");
        assert_eq!(online.executor.calls, 1);
        let error = online.run("save_project()", "{}").unwrap_err();
        assert_eq!(error, SandboxError::SaveProject);
        assert_eq!(online.executor.calls, 1);
    }

    #[test]
    fn route_ignores_both_switches() {
        let mut settings = Settings::default();
        assert_eq!(
            route_for(&settings, SandboxRoute::Local),
            SandboxRoute::Local
        );
        assert_eq!(
            route_for(&settings, SandboxRoute::Online),
            SandboxRoute::Online
        );
        settings.model.cloud = true;
        settings.sandbox.online = false;
        assert_eq!(
            route_for(&settings, SandboxRoute::Online),
            SandboxRoute::Online
        );
        assert_eq!(
            route_for(&settings, SandboxRoute::Local),
            SandboxRoute::Local
        );
        settings.model.cloud = false;
        settings.sandbox.online = true;
        assert_eq!(
            route_for(&settings, SandboxRoute::Online),
            SandboxRoute::Online
        );
        assert_eq!(
            route_for(&settings, SandboxRoute::Local),
            SandboxRoute::Local
        );
        settings.model.cloud = true;
        settings.sandbox.online = true;
        assert_eq!(
            route_for(&settings, SandboxRoute::Local),
            SandboxRoute::Local
        );
        assert_eq!(
            route_for(&settings, SandboxRoute::Online),
            SandboxRoute::Online
        );
    }
}

#[cfg(test)]
mod path_tests {
    use super::path_hit;

    #[test]
    fn a_windows_path_is_found_inside_json_too() {
        let path = r"C:\Users\me\Project";
        let input = serde_json::json!({ "p": path }).to_string();
        assert!(!input.contains(path));
        assert!(path_hit(path, "1", &input));
        assert!(path_hit(path, &format!("let p = `{path}`;"), "{}"));
        assert!(!path_hit(path, "1", "{}"));
        assert!(!path_hit("", "1", &input));
    }

    #[test]
    fn the_switches_choose_the_runner() {
        struct Echo;
        impl super::Sandbox for Echo {
            fn run(&mut self, _source: &str, input: &str) -> Result<String, super::SandboxError> {
                Ok(input.to_owned())
            }
        }
        let mut settings = cutlass_settings::Settings::default();
        let mut on = super::Switched::from_settings(&settings, Echo);
        assert_eq!(super::Sandbox::run(&mut on, "x", "{}").unwrap(), "{}");
        settings.sandbox.local = false;
        let mut off = super::Switched::from_settings(&settings, Echo);
        assert_eq!(
            super::Sandbox::run(&mut off, "x", "{}"),
            Err(super::SandboxError::AllOff)
        );
        settings.sandbox.online = true;
        let mut online = super::Switched::from_settings(&settings, Echo);
        let error = super::Sandbox::run(&mut online, "x", "{}").unwrap_err();
        assert_eq!(error, super::SandboxError::OnlineUnavailable);
        assert!(error.to_string().contains("account"));
    }

    #[cfg(unix)]
    #[test]
    fn a_runner_that_fails_is_stopped_and_does_not_hold_the_caller() {
        use std::ffi::OsString;
        use std::path::PathBuf;
        use std::time::{Duration, Instant};

        use super::{ProcessExecutor, SandboxError, SandboxExecutor};

        // A runner that never reads its input and never answers, handed a
        // call longer than a pipe holds: it is stopped at the limit, where
        // writing the call once waited on it for good.
        let long = "a".repeat(2 * 1024 * 1024);
        let mut silent = ProcessExecutor::new(
            PathBuf::from("/bin/sleep"),
            vec![OsString::from("30")],
            Duration::from_millis(300),
        );
        let asked = Instant::now();
        let error = silent.execute(&long, "{}").unwrap_err();
        assert!(
            matches!(&error, SandboxError::Executor(why) if why.contains("ran past")),
            "{error}"
        );
        assert!(
            asked.elapsed() < Duration::from_secs(10),
            "{:?}",
            asked.elapsed()
        );
        // One that never stops writing is stopped as soon as it has written
        // more than an answer may be, not read to the end or to the limit.
        let mut endless = ProcessExecutor::new(
            PathBuf::from("/usr/bin/yes"),
            Vec::new(),
            Duration::from_secs(60),
        );
        let asked = Instant::now();
        let error = endless.execute("1 + 1", "{}").unwrap_err();
        assert_eq!(
            error,
            SandboxError::Executor(
                "the script's answer is larger than 8 MB; end the script with less".to_owned()
            )
        );
        assert!(
            asked.elapsed() < Duration::from_secs(30),
            "{:?}",
            asked.elapsed()
        );
        // One that ends at once without a word has not answered.
        let mut mute = ProcessExecutor::new(
            PathBuf::from("/usr/bin/true"),
            Vec::new(),
            Duration::from_secs(10),
        );
        let error = mute.execute("1 + 1", "{}").unwrap_err();
        assert_eq!(
            error,
            SandboxError::Executor("the runner did not answer".to_owned())
        );
        // One that is not there is named.
        let mut missing = ProcessExecutor::new(
            PathBuf::from("/no/such/runner"),
            Vec::new(),
            Duration::from_secs(10),
        );
        let error = missing.execute("1 + 1", "{}").unwrap_err();
        assert!(
            matches!(&error, SandboxError::Executor(why) if why.contains("/no/such/runner")),
            "{error}"
        );
        // Each call's scratch folder is gone once it has ended, however it
        // ended.
        let prefix = format!("cutlass-sandbox-{}-", std::process::id());
        let left: Vec<_> = std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }
}
