//! Whether a phone's GPU may run the AI tools' models.
//!
//! The desktop runs [`cutlass_vision::check_gpu`] in a process of its own,
//! because a broken driver can take the process with it. A phone app cannot
//! start one, so the check runs inside the app, once per device, and its
//! answer is kept in a small file: the device (as the app names it, with
//! its system version) and what was found. The file says "running" while
//! the check runs, so a check that took the app down is read on the next
//! launch as a failure and never run again on that device: the models then
//! stay on the CPU there. A new system version or a new build of Cutlass
//! checks again.

use std::path::Path;
use std::sync::Mutex;

use cutlass_vision::{Compute, GpuCheck};

/// The file the answer is kept in, in the GPU checks folder.
const RECORD: &str = "vision-gpu";

const RUNNING: &str = "running";
const PASSED: &str = "passed";
const PASSED_HALF: &str = "passed half";
const FAILED: &str = "failed";

/// This process's answer, once settled.
static SETTLED: Mutex<Option<Compute>> = Mutex::new(None);

/// What the kept answer says about the device keyed `key`.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Kept {
    /// Nothing for this device: check it.
    Unknown,
    Passed(GpuCheck),
    /// It failed, or the app ended while it ran.
    Failed,
}

/// The key a record is kept under: the device and this build.
fn key(device: &str) -> String {
    format!(
        "{} cutlass {}",
        device.replace('\n', " ").trim(),
        env!("CARGO_PKG_VERSION")
    )
}

fn read(folder: &Path, key: &str) -> Kept {
    let Ok(text) = std::fs::read_to_string(folder.join(RECORD)) else {
        return Kept::Unknown;
    };
    let mut lines = text.lines();
    if lines.next() != Some(key) {
        return Kept::Unknown;
    }
    match lines.next().map(str::trim) {
        Some(PASSED_HALF) => Kept::Passed(GpuCheck { half: true }),
        Some(PASSED) => Kept::Passed(GpuCheck { half: false }),
        Some(RUNNING | FAILED) => Kept::Failed,
        _ => Kept::Unknown,
    }
}

fn write(folder: &Path, key: &str, state: &str, why: &str) {
    let _ = std::fs::create_dir_all(folder);
    let text = format!("{key}\n{state}\n{why}\n");
    if let Err(error) = std::fs::write(folder.join(RECORD), text) {
        cutlass_logger::warn!("the GPU check's answer was not kept: {error}");
    }
}

/// Where the models run on this device: the GPU once
/// [`cutlass_vision::check_gpu`] has passed here, the CPU where it failed,
/// where this build has no GPU path, or where a check took the app down.
/// `folder` keeps the answer (the Cutlass folder's GPU checks folder);
/// `device` names the device and its system version, so either changing
/// checks again. The first call on a device runs the check, which takes a
/// few seconds: call it from a job, off the interface's thread. Settled
/// once a process.
pub fn phone_compute(folder: &Path, device: &str) -> Compute {
    let mut settled = SETTLED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(compute) = *settled {
        return compute;
    }
    let compute = if cutlass_vision::gpu_available() {
        let found = settle(folder, device, cutlass_vision::check_gpu);
        cutlass_vision::trust_gpu(found);
        if found.is_some() {
            Compute::Gpu
        } else {
            Compute::Cpu
        }
    } else {
        Compute::Cpu
    };
    *settled = Some(compute);
    compute
}

/// What the GPU passed on the device named `device`, from the kept answer
/// or by running `check` and keeping its answer; `None` where it failed.
fn settle(
    folder: &Path,
    device: &str,
    check: impl FnOnce() -> Result<GpuCheck, cutlass_vision::VisionError>,
) -> Option<GpuCheck> {
    let key = key(device);
    match read(folder, &key) {
        Kept::Passed(found) => Some(found),
        Kept::Failed => {
            cutlass_logger::info!(
                "the AI models stay on the CPU: this device failed the GPU check"
            );
            None
        }
        Kept::Unknown => {
            write(folder, &key, RUNNING, "");
            let started = std::time::Instant::now();
            match check() {
                Ok(found) => {
                    let state = if found.half { PASSED_HALF } else { PASSED };
                    write(folder, &key, state, "");
                    cutlass_logger::info!(
                        "the GPU passed the vision check in {:.1?}; 16-bit floats: {}",
                        started.elapsed(),
                        found.half
                    );
                    Some(found)
                }
                Err(error) => {
                    write(folder, &key, FAILED, &error.to_string());
                    cutlass_logger::warn!("the AI models stay on the CPU: {error}");
                    None
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("cutlass-ai-trust-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_check_runs_once_per_device_and_build_and_its_answer_is_kept() {
        let dir = folder("kept");
        let key = key("iPhone17,2 iOS 26.1");
        assert_eq!(read(&dir, &key), Kept::Unknown);
        write(&dir, &key, PASSED_HALF, "");
        assert_eq!(read(&dir, &key), Kept::Passed(GpuCheck { half: true }));
        write(&dir, &key, PASSED, "");
        assert_eq!(read(&dir, &key), Kept::Passed(GpuCheck { half: false }));
        // Another system version is another device.
        assert_eq!(
            read(&dir, &super::key("iPhone17,2 iOS 26.2")),
            Kept::Unknown
        );
        assert!(key.contains(env!("CARGO_PKG_VERSION")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_check_that_never_finished_is_a_failure_and_is_not_run_again() {
        let dir = folder("crashed");
        let key = key("Pixel 6 Pro Android 16");
        write(&dir, &key, RUNNING, "");
        assert_eq!(read(&dir, &key), Kept::Failed);
        let ran = std::cell::Cell::new(false);
        let found = settle(&dir, "Pixel 6 Pro Android 16", || {
            ran.set(true);
            Ok(GpuCheck { half: false })
        });
        assert_eq!(found, None);
        assert!(!ran.get());
        write(&dir, &key, FAILED, "the GPU's answers differ");
        assert_eq!(read(&dir, &key), Kept::Failed);
        std::fs::write(dir.join(RECORD), "garbage").unwrap();
        assert_eq!(read(&dir, &key), Kept::Unknown);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_unknown_device_is_checked_and_a_failed_check_keeps_the_cpu() {
        let dir = folder("unknown");
        let found = settle(&dir, "a phone", || Err(cutlass_vision::VisionError::NoGpu));
        assert_eq!(found, None);
        assert_eq!(read(&dir, &key("a phone")), Kept::Failed);
        let text = std::fs::read_to_string(dir.join(RECORD)).unwrap();
        assert!(text.lines().nth(1) == Some(FAILED), "{text}");
        // A pass is kept and read back without checking again.
        let found = settle(&dir, "a second phone", || Ok(GpuCheck { half: true }));
        assert_eq!(found, Some(GpuCheck { half: true }));
        let again = settle(&dir, "a second phone", || panic!("checked twice"));
        assert_eq!(again, Some(GpuCheck { half: true }));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
