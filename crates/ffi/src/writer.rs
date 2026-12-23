//! Writing the project folder off the editor's thread.
//!
//! A save writes about ten files and syncs each to the disk, which takes a
//! phone tens of milliseconds. Every edit saves, so the editor hands the
//! folder over and goes on; one thread writes it, the newest folder first,
//! skipping any it was given while busy. A failure is logged, and answered
//! by the next save or by [`Writer::settle`]. Dropping the writer waits for
//! the last folder, so a closed project is on the disk; it cannot answer
//! one that failed, so a shell settles before it lets go.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use cutlass_session::SavedHistory;
use cutlass_store::{Folder, StoreError};

/// Saves still to write in this process, for [`settle_all`].
static WRITING: Mutex<usize> = Mutex::new(0);
static WRITTEN: Condvar = Condvar::new();

/// Wait until every project handed to a writer in this process is on the
/// disk. Reading or copying a project folder waits for this first.
pub fn settle_all() {
    let mut writing = lock(&WRITING);
    while *writing > 0 {
        writing = WRITTEN
            .wait(writing)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

/// One project folder's writing thread.
#[derive(Debug)]
pub struct Writer {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Debug, Default)]
struct State {
    /// The newest folder not yet written, and the undo history written
    /// after it.
    next: Option<(Folder, SavedHistory)>,
    busy: bool,
    failed: Option<StoreError>,
    stop: bool,
}

impl Writer {
    /// A writer for the folder at `root`, with its thread started.
    pub fn new(root: PathBuf) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("cutlass-save".to_owned())
            .spawn(move || write_loop(&worker, &root))
            .ok();
        Self { shared, thread }
    }

    /// Hand `folder` over to be written, then `history` beside it,
    /// replacing one not yet started. The history's patches are worked out
    /// on the writing thread. Returns the failure of an earlier write, if
    /// one failed since the last answer; `folder` is still taken. Without a
    /// thread, it writes here.
    pub fn save(
        &self,
        folder: Folder,
        history: SavedHistory,
        root: &std::path::Path,
    ) -> Result<(), StoreError> {
        if self.thread.is_none() {
            return cutlass_editor::write_with_history(&folder, root, &history);
        }
        let mut state = lock(&self.shared.state);
        let earlier = state.failed.take();
        if state.next.replace((folder, history)).is_none() && !state.busy {
            *lock(&WRITING) += 1;
        }
        drop(state);
        self.shared.changed.notify_all();
        earlier.map_or(Ok(()), Err)
    }

    /// Wait until every folder handed over is written, and answer the
    /// failure of the last one that failed.
    pub fn settle(&self) -> Result<(), StoreError> {
        let mut state = lock(&self.shared.state);
        while state.next.is_some() || state.busy {
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.failed.take().map_or(Ok(()), Err)
    }
}

/// The wait for a writer's saves, to do away from the thread that owns the
/// writer: a slow disk then holds only the one who asked, not the editor.
#[derive(Debug)]
pub struct Settling {
    shared: Arc<Shared>,
}

impl Writer {
    /// The wait for every folder handed over so far.
    #[must_use]
    pub fn settling(&self) -> Settling {
        Settling {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Settling {
    /// Wait as [`Writer::settle`] does, and answer as it does. The first
    /// to ask after a failure is the one told of it.
    pub fn settle(self) -> Result<(), crate::FfiError> {
        let mut state = lock(&self.shared.state);
        while state.next.is_some() || state.busy {
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state
            .failed
            .take()
            .map_or(Ok(()), |error| Err(crate::FfiError::from(error)))
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        lock(&self.shared.state).stop = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn write_loop(shared: &Shared, root: &std::path::Path) {
    let mut state = lock(&shared.state);
    loop {
        if let Some((folder, history)) = state.next.take() {
            state.busy = true;
            drop(state);
            let written = cutlass_editor::write_with_history(&folder, root, &history);
            state = lock(&shared.state);
            state.busy = false;
            if let Err(error) = written {
                cutlass_logger::error!("save: {}: {error}", root.display());
                state.failed = Some(error);
            }
            if state.next.is_none() {
                let mut writing = lock(&WRITING);
                *writing = writing.saturating_sub(1);
                drop(writing);
                WRITTEN.notify_all();
            }
            shared.changed.notify_all();
            continue;
        }
        if state.stop {
            return;
        }
        state = shared
            .changed
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_store::Draft;

    #[test]
    fn a_handed_over_folder_is_on_the_disk_once_settled_and_after_drop() {
        let temp = tempfile_dir("writer");
        let root = temp.join("project");
        let writer = Writer::new(root.clone());
        let mut folder = Folder::new(Draft::empty("draft-a"));
        writer
            .save(folder.clone(), SavedHistory::default(), &root)
            .unwrap();
        writer.settle().unwrap();
        settle_all();
        assert!(root.join("draft_info.json").exists());

        // Many saves in a row write the newest last.
        for name in ["one", "two", "three"] {
            folder.draft.name = name.to_owned();
            writer
                .save(folder.clone(), SavedHistory::default(), &root)
                .unwrap();
        }
        drop(writer);
        let reopened = cutlass_store::open(&root).unwrap();
        assert_eq!(reopened.folder.draft.name, "three");
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn a_failed_write_is_answered_by_the_next_save_or_settle() {
        let temp = tempfile_dir("writer-fail");
        std::fs::create_dir_all(&temp).unwrap();
        // A file where the folder should be cannot be written into.
        let root = temp.join("taken");
        std::fs::write(&root, b"a file").unwrap();
        let writer = Writer::new(root.clone());
        let folder = Folder::new(Draft::empty("draft-a"));
        writer
            .save(folder.clone(), SavedHistory::default(), &root)
            .unwrap();
        assert!(writer.settle().is_err());
        assert!(writer.settle().is_ok(), "a failure is answered once");
        writer
            .save(folder.clone(), SavedHistory::default(), &root)
            .unwrap();
        settle_all();
        assert!(writer.save(folder, SavedHistory::default(), &root).is_err());
        drop(writer);
        let _ = std::fs::remove_dir_all(&temp);
    }

    fn tempfile_dir(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "cutlass-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }
}
