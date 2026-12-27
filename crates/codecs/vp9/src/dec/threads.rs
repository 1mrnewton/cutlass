//! Worker threads that reconstruct frames while the caller parses the
//! next one.
//!
//! Jobs start in the order they are sent, so a frame's reconstruction is
//! always running before a later frame's, which may wait on its rows; a
//! worker that waits never waits on a job no worker has started.
//!
//! Each job says how many bytes of picture it makes, and [`Workers::run`]
//! waits before it queues one past the bytes that may be in the making. A
//! stream may parse far faster than it reconstructs, and its frames need
//! not be shown, so nothing after the decoder can hold it back. The jobs
//! are counted too ([`JOBS_PER_WORKER`]): one also holds its frame's syntax
//! and its worker's scratch, which for a tiny picture are far more bytes
//! than the picture.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

type Job = Box<dyn FnOnce() + Send + 'static>;

/// The most pictures in the making for each worker: twice what
/// [`crate::decode`] lets wait to go out, as some are never shown.
const JOBS_PER_WORKER: usize = 4;

/// The bytes of the pictures queued or being made.
#[derive(Default)]
struct Load {
    bytes: Mutex<LoadBytes>,
    less: Condvar,
}

#[derive(Clone, Copy, Default)]
struct LoadBytes {
    now: usize,
    /// The pictures those bytes are of.
    jobs: usize,
    /// The most bytes there have been.
    #[cfg(test)]
    peak: usize,
    /// The most pictures there have been.
    #[cfg(test)]
    peak_jobs: usize,
}

impl Load {
    fn lock(&self) -> MutexGuard<'_, LoadBytes> {
        match self.bytes.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    /// Waits until a picture of `bytes` more fits in `budget` and among
    /// `most` pictures, or nothing is left to wait for, and adds it.
    fn add(self: &Arc<Self>, bytes: usize, budget: usize, most: usize) -> Room {
        let mut load = self.lock();
        while load.jobs > 0 && (load.now.saturating_add(bytes) > budget || load.jobs >= most) {
            load = match self.less.wait(load) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
        load.now = load.now.saturating_add(bytes);
        load.jobs = load.jobs.saturating_add(1);
        #[cfg(test)]
        {
            load.peak = load.peak.max(load.now);
            load.peak_jobs = load.peak_jobs.max(load.jobs);
        }
        Room {
            load: Arc::clone(self),
            bytes,
        }
    }
}

/// A picture's place among those in the making ([`Workers::room`]), given
/// back when its job is gone, however it ended.
pub struct Room {
    load: Arc<Load>,
    bytes: usize,
}

impl Drop for Room {
    fn drop(&mut self) {
        let mut load = self.load.lock();
        load.now = load.now.saturating_sub(self.bytes);
        load.jobs = load.jobs.saturating_sub(1);
        drop(load);
        self.load.less.notify_all();
    }
}

pub struct Workers {
    tx: Option<Sender<Job>>,
    joins: Vec<JoinHandle<()>>,
    count: usize,
    load: Arc<Load>,
    /// The most bytes of picture that may be in the making.
    budget: usize,
    /// Set when a job panicked: its picture is not to be trusted.
    failed: Arc<AtomicBool>,
}

impl Workers {
    /// `count` threads that make at most `budget` bytes of pictures at a
    /// time (or one picture); `None` when none could start.
    pub fn new(count: usize, budget: usize) -> Option<Self> {
        let (tx, rx) = channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let failed = Arc::new(AtomicBool::new(false));
        let mut joins = Vec::with_capacity(count);
        for _ in 0..count {
            let rx: Arc<Mutex<Receiver<Job>>> = Arc::clone(&rx);
            let failed = Arc::clone(&failed);
            let spawned = std::thread::Builder::new()
                .name(String::from("cutlass-vp9"))
                .spawn(move || {
                    loop {
                        let job = {
                            let guard = match rx.lock() {
                                Ok(g) => g,
                                Err(p) => p.into_inner(),
                            };
                            guard.recv()
                        };
                        match job {
                            Ok(job) => {
                                if catch_unwind(AssertUnwindSafe(job)).is_err() {
                                    failed.store(true, Ordering::Release);
                                }
                            }
                            Err(_) => break,
                        }
                    }
                });
            match spawned {
                Ok(j) => joins.push(j),
                Err(_) => break,
            }
        }
        if joins.is_empty() {
            return None;
        }
        Some(Self {
            tx: Some(tx),
            count: joins.len(),
            joins,
            load: Arc::default(),
            budget,
            failed,
        })
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// The most bytes of picture that may be in the making.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// The most bytes of picture there have been in the making.
    #[cfg(test)]
    pub fn peak(&self) -> usize {
        self.load.lock().peak
    }

    /// The most pictures there have been in the making.
    #[cfg(test)]
    pub fn peak_jobs(&self) -> usize {
        self.load.lock().peak_jobs
    }

    /// Whether a job has panicked since the last call.
    pub fn take_failure(&self) -> bool {
        self.failed.swap(false, Ordering::AcqRel)
    }

    /// Waits for room to make `bytes` of picture. The caller takes the
    /// picture's buffer after this and hands the place to [`Self::run`].
    pub fn room(&self, bytes: usize) -> Room {
        let most = self.count.saturating_mul(JOBS_PER_WORKER);
        self.load.add(bytes, self.budget, most)
    }

    /// Runs `job` on a worker, or here if the workers are gone.
    pub fn run(&self, room: Room, job: impl FnOnce() + Send + 'static) {
        let job: Job = Box::new(move || {
            // Dropped after the job and all it held, or as it unwinds.
            let _room = room;
            job();
        });
        match &self.tx {
            Some(tx) => {
                if let Err(back) = tx.send(job) {
                    (back.0)();
                }
            }
            None => job(),
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.tx.take();
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{JOBS_PER_WORKER, Workers};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn a_picture_past_the_budget_waits_for_the_ones_in_the_making() {
        let workers = Workers::new(4, 100).expect("workers");
        let done = Arc::new(AtomicBool::new(false));
        let set = Arc::clone(&done);
        workers.run(workers.room(60), move || {
            std::thread::sleep(Duration::from_millis(100));
            set.store(true, Ordering::Release);
        });
        // (Room for this one beside it.)
        workers.run(workers.room(40), || {});
        let room = workers.room(60);
        assert!(done.load(Ordering::Acquire), "taken while 60 were held");
        workers.run(room, || {});
        // One larger than the budget goes alone.
        workers.run(workers.room(1000), || {});
        drop(workers.room(1));
        assert_eq!(workers.peak(), 1000);
    }

    /// Pictures too small for the byte budget to hold back.
    #[test]
    fn pictures_in_the_making_are_bounded_in_count() {
        let workers = Workers::new(1, usize::MAX).expect("workers");
        let ran = Arc::new(AtomicUsize::new(0));
        for i in 0..40 {
            let room = workers.room(1);
            let before = ran.load(Ordering::Acquire);
            assert!(i < before + JOBS_PER_WORKER, "job {i} after {before}");
            let ran = Arc::clone(&ran);
            workers.run(room, move || {
                std::thread::sleep(Duration::from_millis(2));
                ran.fetch_add(1, Ordering::Release);
            });
        }
        assert_eq!(workers.peak_jobs(), JOBS_PER_WORKER);
    }

    #[test]
    fn a_job_that_panics_gives_its_room_back() {
        let workers = Workers::new(2, 100).expect("workers");
        workers.run(workers.room(100), || {
            panic!("a job that fails, for the test")
        });
        drop(workers.room(100));
        assert!(!workers.joins.is_empty());
    }
}
