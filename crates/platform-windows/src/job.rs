//! Ending a child process with this one.
//!
//! A process that is ended from outside, as an agent's host ends a server it
//! is done with, runs none of its own closing code, and a child it started
//! goes on without it. A child in a job that ends its processes when the
//! job's last handle closes does not: this process holds the only handle,
//! and Windows closes it however the process ends
//! (<https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_limit_information>).

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::os::windows::io::AsRawHandle;
use std::process::Child;
use std::ptr;
use std::sync::OnceLock;

/// `JobObjectExtendedLimitInformation`.
const EXTENDED_LIMITS: u32 = 9;
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
const END_ON_CLOSE: u32 = 0x2000;

/// `JOBOBJECT_BASIC_LIMIT_INFORMATION`.
#[repr(C)]
#[derive(Default)]
struct BasicLimits {
    process_time: i64,
    job_time: i64,
    flags: u32,
    least_working_set: usize,
    most_working_set: usize,
    processes: u32,
    affinity: usize,
    priority: u32,
    scheduling: u32,
}

/// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`.
#[repr(C)]
#[derive(Default)]
struct ExtendedLimits {
    basic: BasicLimits,
    io: [u64; 6],
    process_memory: usize,
    job_memory: usize,
    most_process_memory: usize,
    most_job_memory: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(security: *const c_void, name: *const u16) -> *mut c_void;
    fn SetInformationJobObject(
        job: *mut c_void,
        class: u32,
        information: *const c_void,
        length: u32,
    ) -> i32;
    fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

/// The job's handle, open until this process ends.
struct Job(*mut c_void);

// SAFETY: a kernel handle is a number that any thread of the process may
// use, and this one is only ever given processes.
unsafe impl Send for Job {}
// SAFETY: as above. Windows lets several threads give one job processes at
// once.
unsafe impl Sync for Job {}

/// The job that ends its processes with this one. It is made at first use
/// and never closed here, so Windows closes it as this process ends.
fn job() -> Option<&'static Job> {
    static JOB: OnceLock<Option<Job>> = OnceLock::new();
    JOB.get_or_init(|| {
        // SAFETY: both pointers may be null: default security, no name.
        let job = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if job.is_null() {
            return None;
        }
        let limits = ExtendedLimits {
            basic: BasicLimits {
                flags: END_ON_CLOSE,
                ..BasicLimits::default()
            },
            ..ExtendedLimits::default()
        };
        // SAFETY: `job` was just made, `limits` is the structure this
        // class takes and outlives the call, and the length is its size.
        let set = unsafe {
            SetInformationJobObject(
                job,
                EXTENDED_LIMITS,
                (&raw const limits).cast(),
                size_of::<ExtendedLimits>() as u32,
            )
        };
        if set == 0 {
            // SAFETY: the handle is this function's own and is not used
            // again.
            unsafe { CloseHandle(job) };
            return None;
        }
        Some(Job(job))
    })
    .as_ref()
}

/// Have Windows end `child`, and whatever it starts, when this process
/// ends, however that happens. False when Windows refused: the child then
/// outlives a process that is ended from outside, as it did before.
pub fn end_with_this_process(child: &Child) -> bool {
    let Some(job) = job() else {
        return false;
    };
    // SAFETY: the job's handle is never closed, and the child's is open
    // while `child` is borrowed.
    unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) != 0 }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;

    /// Set for the copy of this test that plays the process to be ended.
    const ENDED: &str = "CUTLASS_TEST_ENDED_FROM_OUTSIDE";

    /// A process starts a child that would run for minutes and is ended
    /// from outside. The child writes to the process's own output, so that
    /// output closes only once the child is gone too.
    #[test]
    fn a_child_ends_with_a_process_that_is_ended_from_outside() {
        if std::env::var_os(ENDED).is_some() {
            let mut child = Command::new("ping")
                .args(["-n", "300", "127.0.0.1"])
                .stdin(Stdio::null())
                .spawn()
                .expect("ping");
            assert!(super::end_with_this_process(&child));
            println!("started {}", child.id());
            let _ = child.wait();
            return;
        }
        let mut ended = Command::new(std::env::current_exe().expect("this test"))
            .args([
                "job::tests::a_child_ends_with_a_process_that_is_ended_from_outside",
                "--exact",
                "--nocapture",
            ])
            .env(ENDED, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("a copy of this test");
        let mut said = BufReader::new(ended.stdout.take().expect("its output"));
        let child = loop {
            let mut line = String::new();
            assert_ne!(said.read_line(&mut line).expect("a line"), 0, "no child");
            if let Some(id) = line.trim().strip_prefix("started ") {
                break id.to_owned();
            }
        };
        ended.kill().expect("end it");
        ended.wait().expect("it ended");
        let (send, closed) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = said.read_to_end(&mut Vec::new());
            let _ = send.send(());
        });
        let gone = closed.recv_timeout(Duration::from_secs(20)).is_ok();
        if !gone {
            let _ = Command::new("taskkill")
                .args(["/PID", &child, "/F"])
                .output();
        }
        assert!(gone, "the child outlived the process that started it");
    }
}
