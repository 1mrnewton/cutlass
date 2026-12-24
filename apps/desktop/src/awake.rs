//! Keeping the computer from its idle sleep while a job runs.

/// While this is held the computer does not sleep by its idle timer. Where
/// the system has no way to ask, it is held for nothing.
pub(crate) struct Awake {
    #[cfg(target_os = "macos")]
    _held: cutlass_platform_apple::Awake,
    #[cfg(target_os = "windows")]
    _held: cutlass_platform_windows::Awake,
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    _held: Option<Held>,
}

impl Awake {
    /// Stay awake for the job `label`, on the thread that runs it.
    pub(crate) fn hold(label: &str) -> Self {
        Self {
            #[cfg(target_os = "macos")]
            _held: cutlass_platform_apple::Awake::hold(&format!("Cutlass: {label}")),
            #[cfg(target_os = "windows")]
            _held: {
                let _ = label;
                cutlass_platform_windows::Awake::hold()
            },
            #[cfg(not(any(target_os = "macos", target_os = "windows")))]
            _held: Held::start(inhibitor(label)),
        }
    }
}

/// systemd's own tool, holding its lock for as long as `cat` has an input
/// to wait on. A system without it, or that refuses, sleeps as before.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn inhibitor(label: &str) -> std::process::Command {
    let mut command = std::process::Command::new("systemd-inhibit");
    command
        .args(["--what=idle:sleep", "--mode=block", "--who=Cutlass"])
        .arg(format!("--why={label}"))
        .arg("cat");
    command
}

/// A command that runs until its input closes: when this is dropped, or
/// when Cutlass ends in any way. Built for the tests only where they use
/// it, as Windows has no test of it and would find it unused.
#[cfg(any(all(test, unix), not(any(target_os = "macos", target_os = "windows"))))]
struct Held(std::process::Child);

#[cfg(any(all(test, unix), not(any(target_os = "macos", target_os = "windows"))))]
impl Held {
    fn start(mut command: std::process::Command) -> Option<Self> {
        use std::process::Stdio;
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map(Self)
            .ok()
    }
}

#[cfg(any(all(test, unix), not(any(target_os = "macos", target_os = "windows"))))]
impl Drop for Held {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        // One still asking for leave would not end with its input.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[cfg(test)]
mod tests {
    /// The assertions the system lists for this process.
    #[cfg(target_os = "macos")]
    fn assertions() -> String {
        let said = std::process::Command::new("/usr/bin/pmset")
            .args(["-g", "assertions"])
            .output()
            .unwrap();
        let ours = format!("pid {}(", std::process::id());
        String::from_utf8_lossy(&said.stdout)
            .lines()
            .filter(|line| line.contains(&ours))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_job_keeps_the_mac_awake_until_it_ends() {
        use std::time::{Duration, Instant};
        let label = "awake-test-job";
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let job = crate::jobs::Job::start(label, move |_| {
            let _ = gate.recv();
        })
        .unwrap();
        // The label tells this job's from those of tests run beside it.
        let listed = |want: bool| {
            let until = Instant::now() + Duration::from_secs(10);
            loop {
                let found = assertions();
                let held = found
                    .lines()
                    .any(|line| line.contains("IdleSystemSleep") && line.contains(label));
                if held == want {
                    return true;
                }
                if Instant::now() > until {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        assert!(listed(true), "{}", assertions());
        go.send(()).unwrap();
        assert!(listed(false), "{}", assertions());
        drop(job);
    }

    #[cfg(unix)]
    #[test]
    fn a_held_command_ends_when_it_is_let_go() {
        let held = super::Held::start(std::process::Command::new("cat")).unwrap();
        let id = held.0.id().to_string();
        let runs = || {
            std::process::Command::new("kill")
                .args(["-0", &id])
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap()
                .success()
        };
        assert!(runs());
        drop(held);
        assert!(!runs());
        assert!(super::Held::start(std::process::Command::new("no-such-tool")).is_none());
    }
}
