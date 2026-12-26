//! Whose turn it is: a fetcher fetches only so many files at once, and the
//! rest wait in line.
//!
//! A row on screen is before a file nothing shows, and of two alike the one
//! asked for first. A file that is being fetched is not stopped for one that
//! comes later, whatever either is.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::Priority;

/// How often a file that waits looks whether it was stopped.
const LOOK: Duration = Duration::from_millis(20);

/// How soon a file should run and when it was asked for: the least is next.
type Place = (u8, u64);

struct Line {
    /// How many files may be fetched at once.
    files: usize,
    /// How many are.
    running: usize,
    /// The number the next file asked for is given.
    next: u64,
    waiting: Vec<Place>,
}

/// The line of one fetcher.
pub(crate) struct Queue {
    line: Mutex<Line>,
    moved: Condvar,
}

impl Queue {
    /// A line that lets `files` be fetched at once, at least one.
    pub(crate) fn new(files: usize) -> Arc<Self> {
        Arc::new(Self {
            line: Mutex::new(Line {
                files: files.max(1),
                running: 0,
                next: 0,
                waiting: Vec::new(),
            }),
            moved: Condvar::new(),
        })
    }

    /// Let `files` be fetched at once from now on, at least one. A file
    /// that already has its turn keeps it.
    pub(crate) fn at_once(&self, files: usize) {
        self.line().files = files.max(1);
        self.moved.notify_all();
    }

    /// Stand in line. Called where the file is asked for, so that the line
    /// is in the order of the asking and not of the threads' starting.
    pub(crate) fn enter(self: &Arc<Self>, priority: Priority) -> Waiting {
        let mut line = self.line();
        let soon = match priority {
            Priority::Visible => 0,
            Priority::Background => 1,
        };
        let place = (soon, line.next);
        line.next += 1;
        line.waiting.push(place);
        Waiting {
            queue: Arc::clone(self),
            place,
        }
    }

    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A place in the line. Dropped before its turn came, it is given up and
/// the one behind moves up.
pub(crate) struct Waiting {
    queue: Arc<Queue>,
    place: Place,
}

impl Waiting {
    /// Wait for the turn. `None` when `stop` was set first, which is looked
    /// at every [`LOOK`]: the place is given up.
    pub(crate) fn turn(self, stop: &AtomicBool) -> Option<Turn> {
        let mut line = self.queue.line();
        loop {
            if stop.load(Ordering::SeqCst) {
                drop(line);
                return None;
            }
            if line.running < line.files && line.waiting.iter().min() == Some(&self.place) {
                line.waiting.retain(|place| *place != self.place);
                line.running += 1;
                drop(line);
                // There may be room for the one behind as well.
                self.queue.moved.notify_all();
                return Some(Turn {
                    queue: Arc::clone(&self.queue),
                });
            }
            line = self
                .queue
                .moved
                .wait_timeout(line, LOOK)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut line = self.queue.line();
        let before = line.waiting.len();
        line.waiting.retain(|place| *place != self.place);
        if line.waiting.len() != before {
            self.queue.moved.notify_all();
        }
    }
}

/// The right to fetch one file. Dropped, it is given to the next in line,
/// however the fetching ended.
pub(crate) struct Turn {
    queue: Arc<Queue>,
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut line = self.queue.line();
        line.running = line.running.saturating_sub(1);
        drop(line);
        self.queue.moved.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::Duration;

    use super::Queue;
    use crate::Priority;

    #[test]
    fn turns_go_to_a_row_on_screen_first_and_then_to_the_one_asked_for_first() {
        let queue = Queue::new(1);
        let stop = AtomicBool::new(false);
        let first = queue.enter(Priority::Background).turn(&stop).expect("turn");
        let waiting = [
            ("behind", queue.enter(Priority::Background)),
            ("shown", queue.enter(Priority::Visible)),
            ("last behind", queue.enter(Priority::Background)),
            ("shown later", queue.enter(Priority::Visible)),
        ];
        let order = Mutex::new(Vec::new());
        thread::scope(|scope| {
            for (name, place) in waiting {
                let (order, stop) = (&order, &stop);
                scope.spawn(move || {
                    let turn = place.turn(stop).expect("turn");
                    order.lock().unwrap().push(name);
                    drop(turn);
                });
            }
            // One at a time: nobody goes while the first has its turn.
            thread::sleep(Duration::from_millis(100));
            assert!(order.lock().unwrap().is_empty());
            drop(first);
        });
        assert_eq!(
            order.into_inner().unwrap(),
            ["shown", "shown later", "behind", "last behind"]
        );
    }

    #[test]
    fn a_file_stopped_while_it_waits_gets_no_turn_and_is_in_nobodys_way() {
        let queue = Queue::new(2);
        let (go, stopped) = (AtomicBool::new(false), AtomicBool::new(true));
        // Two at once.
        let first = queue.enter(Priority::Visible).turn(&go).expect("turn");
        let second = queue.enter(Priority::Visible).turn(&go).expect("turn");
        // The third would wait, and is stopped: it leaves the line.
        let third = queue.enter(Priority::Visible);
        let fourth = queue.enter(Priority::Background);
        assert!(third.turn(&stopped).is_none());
        // So does one whose place is dropped before it waited at all.
        drop(queue.enter(Priority::Visible));
        drop(first);
        let fourth = fourth.turn(&go).expect("turn");
        drop((second, fourth));
        // Both turns are back.
        let again = [Priority::Visible, Priority::Background]
            .map(|priority| queue.enter(priority).turn(&go).expect("turn"));
        drop(again);
    }

    #[test]
    fn a_stop_ends_a_wait_and_more_room_lets_a_waiting_file_in() {
        let queue = Queue::new(1);
        let go = AtomicBool::new(false);
        let first = queue.enter(Priority::Visible).turn(&go).expect("turn");
        let stop = AtomicBool::new(false);
        thread::scope(|scope| {
            let stopped = scope.spawn(|| queue.enter(Priority::Visible).turn(&stop).is_none());
            thread::sleep(Duration::from_millis(50));
            stop.store(true, Ordering::SeqCst);
            assert!(stopped.join().unwrap(), "a stopped file was given a turn");

            let let_in = scope.spawn(|| queue.enter(Priority::Visible).turn(&go).is_some());
            thread::sleep(Duration::from_millis(50));
            assert!(!let_in.is_finished(), "a second file ran beside the first");
            queue.at_once(2);
            assert!(let_in.join().unwrap());
        });
        drop(first);
        // Never fewer than one at once.
        queue.at_once(0);
        drop(queue.enter(Priority::Visible).turn(&go).expect("turn"));
    }
}
