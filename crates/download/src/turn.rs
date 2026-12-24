//! One download of a model at a time.
//!
//! Two projects can ask for the same model. Its files are written under
//! fixed names, so a second download beside the first took the first one's
//! pieces away and fetched them all again.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// The folders being worked in, each with how much of its work is done, as
/// the bits of an `f32`.
static BUSY: Mutex<Vec<(PathBuf, Arc<AtomicU32>)>> = Mutex::new(Vec::new());

/// The right to work in one folder, until dropped.
struct Turn {
    folder: PathBuf,
    done: Arc<AtomicU32>,
}

impl Turn {
    /// The turn for `folder`, or how far the one who has it is.
    fn take(folder: &Path) -> Result<Self, f32> {
        let mut busy = BUSY.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, done)) = busy.iter().find(|(held, _)| held == folder) {
            return Err(f32::from_bits(done.load(Ordering::Relaxed)));
        }
        let done = Arc::new(AtomicU32::new(0));
        busy.push((folder.to_path_buf(), Arc::clone(&done)));
        Ok(Self {
            folder: folder.to_path_buf(),
            done,
        })
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        BUSY.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(held, _)| *held != self.folder);
    }
}

/// Whether a call in this process is at work in a model's `folder` now:
/// fetching it or unpacking it, having asked for its room itself.
#[must_use]
pub fn at_work_in(folder: &Path) -> bool {
    BUSY.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .any(|(held, _)| held == folder)
}

/// Do `work` in a model's `folder` once no other call in this process does,
/// so `work` should first look whether the model is there by now.
///
/// While it waits, `fraction` hears how far the other one is, and
/// `cancelled` is asked about ten times a second; yes ends the wait and
/// leaves the other one alone. `work` is handed the `fraction` to tell.
///
/// # Errors
///
/// What `work` answers, or that the wait was stopped.
pub fn one_at_a_time<T>(
    folder: &Path,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
    work: impl FnOnce(&dyn Fn(f32)) -> Result<T, String>,
) -> Result<T, String> {
    let turn = loop {
        match Turn::take(folder) {
            Ok(turn) => break turn,
            Err(done) => {
                fraction(done);
                if cancelled() {
                    return Err("the download was stopped".to_owned());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    };
    work(&|part| {
        turn.done.store(part.to_bits(), Ordering::Relaxed);
        fraction(part);
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::one_at_a_time;

    #[test]
    fn a_second_call_waits_hears_the_first_and_finds_its_work_done() {
        let folder = Path::new("/turn/second");
        let done = AtomicBool::new(false);
        let runs = AtomicUsize::new(0);
        let heard = Mutex::new(Vec::new());
        let (started, first_runs) = mpsc::channel();
        let (go, wait) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let wait = wait;
                one_at_a_time(folder, &|| false, &|_| {}, |fraction| {
                    fraction(0.5);
                    started.send(()).unwrap();
                    let _ = wait.recv_timeout(Duration::from_secs(5));
                    runs.fetch_add(1, Ordering::SeqCst);
                    done.store(true, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
            });
            first_runs.recv().unwrap();
            let said = AtomicBool::new(false);
            one_at_a_time(
                folder,
                &|| false,
                &|part| {
                    heard.lock().unwrap().push(part);
                    // The first goes on only once this one is seen waiting.
                    if !said.swap(true, Ordering::SeqCst) {
                        let _ = go.send(());
                    }
                },
                |_| {
                    if !done.load(Ordering::SeqCst) {
                        runs.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(())
                },
            )
            .unwrap();
        });
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert_eq!(heard.lock().unwrap()[0], 0.5);
    }

    #[test]
    fn a_wait_can_be_stopped_and_another_folder_does_not_wait() {
        let folder = Path::new("/turn/stopped");
        assert!(!super::at_work_in(folder));
        one_at_a_time(folder, &|| false, &|_| {}, |_| {
            assert!(super::at_work_in(folder));
            assert!(!super::at_work_in(Path::new("/turn/other")));
            let error = one_at_a_time(folder, &|| true, &|_| {}, |_| Ok(())).unwrap_err();
            assert!(error.contains("stopped"), "{error}");
            one_at_a_time(Path::new("/turn/other"), &|| true, &|_| {}, |_| Ok(()))
        })
        .unwrap();
    }

    #[test]
    fn a_failed_turn_is_given_back() {
        let folder = Path::new("/turn/failed");
        let failed: Result<(), _> =
            one_at_a_time(folder, &|| false, &|_| {}, |_| Err("no".to_owned()));
        assert_eq!(failed, Err("no".to_owned()));
        assert_eq!(one_at_a_time(folder, &|| true, &|_| {}, |_| Ok(7)), Ok(7));
    }
}
