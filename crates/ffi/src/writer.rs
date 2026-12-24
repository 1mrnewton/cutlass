//! Writing the project folder off the editor's thread.
//!
//! A save writes about ten files and syncs each to the disk, which takes a
//! phone tens of milliseconds. Every edit saves, so the editor hands the
//! folder over and goes on; one thread writes it, the newest folder first,
//! skipping any it was given while busy. A failure is logged, and answered
//! by the next save or by [`Writer::settle`]. Dropping the writer waits for
//! the last folder, so a closed project is on the disk; it cannot answer
//! one that failed, so a shell settles before it lets go.
//!
//! One folder can be open twice in a process: a long job keeps the editor
//! that started it alive after its screen is gone, and the project is
//! opened again. Each open takes a turn, and every write goes through the
//! folder's [`Gate`]: once a later open has written the folder, or the
//! project was deleted, an earlier one is refused, so a job that ends late
//! cannot put its old copy of the project over edits saved since.
//!
//! Asking the gate whether a copy may still save reads one number and
//! never waits: only the threads that write a folder take its lock, one
//! folder's writes at a time, and no lock is shared between folders.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use cutlass_session::SavedHistory;
use cutlass_store::Folder;

use crate::FfiError;

/// Every folder opened in this process, by its canonical path. Locked only
/// to look a gate up, never while a file is written. A folder stays listed
/// after it closes, so a copy still open from before is refused for as
/// long as it lives.
static GATES: Mutex<BTreeMap<PathBuf, Arc<Gate>>> = Mutex::new(BTreeMap::new());
static TURNS: AtomicU64 = AtomicU64::new(1);

/// The turn of a project opened now: later than every open before it.
pub(crate) fn next_turn() -> u64 {
    TURNS.fetch_add(1, Ordering::Relaxed)
}

/// The gate of the folder at `root`, its canonical path.
pub(crate) fn gate(root: &Path) -> Arc<Gate> {
    Arc::clone(lock(&GATES).entry(root.to_path_buf()).or_default())
}

/// One project folder's place among the opens of this process.
#[derive(Debug, Default)]
pub(crate) struct Gate {
    /// The turn of the latest open that has written the folder, or the
    /// turn at which its project was deleted.
    newest: AtomicU64,
    /// Held while the folder's files are written or removed.
    writing: Mutex<()>,
}

impl Gate {
    /// Whether an open later than `turn` has written the folder, or its
    /// project was deleted since. Never waits for a write.
    pub(crate) fn superseded(&self, turn: u64) -> bool {
        self.newest.load(Ordering::Acquire) > turn
    }

    /// Write `folder` to `root` for the open with `turn`, unless a later
    /// open has written it. One write of a folder at a time, so the check
    /// holds while the files are written.
    pub(crate) fn write(
        &self,
        folder: &Folder,
        root: &Path,
        history: &SavedHistory,
        turn: u64,
    ) -> Result<(), FfiError> {
        let _writing = lock(&self.writing);
        if self.superseded(turn) {
            return Err(superseded_error());
        }
        cutlass_editor::write_with_history(folder, root, history)?;
        self.newest.fetch_max(turn, Ordering::AcqRel);
        Ok(())
    }

    /// Run `remove`, which deletes the folder's project, after any write
    /// under way. Once it is gone every copy open now is older than the
    /// folder: none may write its project back, into a folder that a new
    /// project may have taken since.
    pub(crate) fn retire<E>(&self, remove: impl FnOnce() -> Result<(), E>) -> Result<(), E> {
        let _writing = lock(&self.writing);
        remove()?;
        self.newest.fetch_max(next_turn(), Ordering::AcqRel);
        Ok(())
    }
}

/// What a copy of a project is told once a later open has saved, or the
/// project was deleted.
pub(crate) fn superseded_error() -> FfiError {
    FfiError::Refused {
        reason: "This project was opened again and changed, or deleted, so this older copy was not saved"
            .to_owned(),
    }
}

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
    /// The folder's gate, and the turn of the open this writes for.
    gate: Arc<Gate>,
    turn: u64,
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
    failed: Option<FfiError>,
    stop: bool,
}

impl Writer {
    /// A writer for the folder at `root`, behind `gate` and opened at
    /// `turn`, with its thread started.
    pub(crate) fn new(root: PathBuf, gate: Arc<Gate>, turn: u64) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        let through = Arc::clone(&gate);
        let thread = std::thread::Builder::new()
            .name("cutlass-save".to_owned())
            .spawn(move || write_loop(&worker, &root, &through, turn))
            .ok();
        Self {
            shared,
            thread,
            gate,
            turn,
        }
    }

    /// Hand `folder` over to be written, then `history` beside it,
    /// replacing one not yet started. The history's patches are worked out
    /// on the writing thread. Returns the failure of an earlier write, if
    /// one failed since the last answer; `folder` is still taken. Without a
    /// thread, it writes here.
    pub fn save(&self, folder: Folder, history: SavedHistory, root: &Path) -> Result<(), FfiError> {
        if self.thread.is_none() {
            return self.gate.write(&folder, root, &history, self.turn);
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
    pub fn settle(&self) -> Result<(), FfiError> {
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
    pub fn settle(self) -> Result<(), FfiError> {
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

impl Drop for Writer {
    fn drop(&mut self) {
        lock(&self.shared.state).stop = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// While it lives, the saves of one project wait, as on a slow disk.
#[cfg(feature = "test-support")]
#[derive(Debug)]
pub struct HeldSaves {
    let_go: Option<std::sync::mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

/// Hold the saves of the project at `root` once the one under way is done.
#[cfg(feature = "test-support")]
pub fn hold_saves(root: &Path) -> std::io::Result<HeldSaves> {
    let gate = gate(&root.canonicalize()?);
    let (let_go, wait) = std::sync::mpsc::channel::<()>();
    let (tell, held) = std::sync::mpsc::channel::<()>();
    let thread = std::thread::Builder::new().spawn(move || {
        let _writing = lock(&gate.writing);
        let _ = tell.send(());
        let _ = wait.recv();
    })?;
    held.recv().map_err(std::io::Error::other)?;
    Ok(HeldSaves {
        let_go: Some(let_go),
        thread: Some(thread),
    })
}

#[cfg(feature = "test-support")]
impl Drop for HeldSaves {
    fn drop(&mut self) {
        self.let_go = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn write_loop(shared: &Shared, root: &Path, gate: &Gate, turn: u64) {
    let mut state = lock(&shared.state);
    loop {
        if let Some((folder, history)) = state.next.take() {
            state.busy = true;
            drop(state);
            let written = gate.write(&folder, root, &history, turn);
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
        let writer = Writer::new(root.clone(), gate(&root), next_turn());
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
        let writer = Writer::new(root.clone(), gate(&root), next_turn());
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

    #[test]
    fn a_folder_handed_over_before_a_later_open_saved_is_not_written_after_it() {
        let temp = tempfile_dir("writer-turns");
        let root = temp.join("project");
        let (old, new) = (next_turn(), next_turn());
        let mut folder = Folder::new(Draft::empty("draft-a"));
        folder.draft.name = "new".to_owned();
        let gate = gate(&root);
        gate.write(&folder, &root, &SavedHistory::default(), new)
            .unwrap();
        // The older open's writing thread finds the folder taken.
        let writer = Writer::new(root.clone(), Arc::clone(&gate), old);
        folder.draft.name = "old".to_owned();
        writer
            .save(folder.clone(), SavedHistory::default(), &root)
            .unwrap();
        let error = writer.settle().unwrap_err();
        assert!(error.to_string().contains("opened again"), "{error}");
        drop(writer);
        assert!(gate.superseded(old));
        assert!(!gate.superseded(new));
        let reopened = cutlass_store::open(&root).unwrap();
        assert_eq!(reopened.folder.draft.name, "new");
        // The later open goes on saving.
        folder.draft.name = "newer".to_owned();
        gate.write(&folder, &root, &SavedHistory::default(), new)
            .unwrap();
        let reopened = cutlass_store::open(&root).unwrap();
        assert_eq!(reopened.folder.draft.name, "newer");
        let _ = std::fs::remove_dir_all(&temp);
    }

    /// Run `work` on its own thread and say whether it ended within ten
    /// seconds; one that waits on a lock held here never does.
    fn ends(work: impl FnOnce() + Send + 'static) -> bool {
        let (done, ended) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            work();
            let _ = done.send(());
        });
        ended
            .recv_timeout(std::time::Duration::from_secs(10))
            .is_ok()
    }

    #[test]
    fn asking_and_handing_over_do_not_wait_for_a_write_under_way() {
        let temp = tempfile_dir("writer-held");
        let root = temp.join("project");
        let gate = gate(&root);
        let turn = next_turn();
        let writer = Arc::new(Writer::new(root.clone(), Arc::clone(&gate), turn));
        let folder = Folder::new(Draft::empty("draft-a"));
        // A write of this folder is held up on the disk.
        let held = lock(&gate.writing);
        let (asked, handed) = (Arc::clone(&gate), Arc::clone(&writer));
        let (at, taken) = (root.clone(), folder.clone());
        assert!(
            ends(move || {
                // What every edit does: ask, then hand the folder over.
                for _ in 0..3 {
                    assert!(!asked.superseded(turn));
                    handed
                        .save(taken.clone(), SavedHistory::default(), &at)
                        .unwrap();
                }
            }),
            "an edit waited for the write before it"
        );
        assert!(!root.join("draft_info.json").exists(), "the write is held");
        drop(held);
        writer.settle().unwrap();
        assert!(root.join("draft_info.json").exists());
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn one_folder_being_written_does_not_hold_up_another() {
        let temp = tempfile_dir("writer-two");
        let (slow, quick) = (temp.join("slow"), temp.join("quick"));
        let slow_gate = gate(&slow);
        let held = lock(&slow_gate.writing);
        let at = quick.clone();
        assert!(
            ends(move || {
                let folder = Folder::new(Draft::empty("draft-b"));
                gate(&at)
                    .write(&folder, &at, &SavedHistory::default(), next_turn())
                    .unwrap();
            }),
            "another project's write was waited for"
        );
        assert!(quick.join("draft_info.json").exists());
        drop(held);
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn a_retired_folder_refuses_every_copy_open_before_and_takes_one_opened_after() {
        let temp = tempfile_dir("writer-retired");
        let root = temp.join("project");
        let gate = gate(&root);
        let before = next_turn();
        let folder = Folder::new(Draft::empty("draft-a"));
        gate.write(&folder, &root, &SavedHistory::default(), before)
            .unwrap();
        // A removal that fails retires nothing.
        assert!(gate.retire(|| Err::<(), ()>(())).is_err());
        assert!(!gate.superseded(before));
        gate.retire(|| std::fs::remove_dir_all(&root)).unwrap();
        assert!(gate.superseded(before));
        assert!(
            gate.write(&folder, &root, &SavedHistory::default(), before)
                .is_err()
        );
        assert!(!root.exists(), "the deleted project was written back");
        let after = next_turn();
        gate.write(&folder, &root, &SavedHistory::default(), after)
            .unwrap();
        assert!(root.join("draft_info.json").exists());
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
