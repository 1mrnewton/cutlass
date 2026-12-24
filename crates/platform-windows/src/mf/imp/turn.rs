//! One hardware encoder opening or closing at a time.
//!
//! Intel's encoder (`mfx_media_merit_64.dll` 25.12.5.4 on UHD Graphics 770)
//! ends the program with an access violation when an HEVC and an H.264
//! encoder open or close at once on two threads, as an HEVC export beside a
//! render of the preview can. This module's own tests, run side by side,
//! did so nine times in ten, and never with a [`Turn`] taken around both.
//! Encoding itself runs side by side as before.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};

/// The thread whose turn it is, and how many turns it holds.
static INSIDE: Mutex<Option<(ThreadId, usize)>> = Mutex::new(None);
static FREE: Condvar = Condvar::new();

fn inside() -> MutexGuard<'static, Option<(ThreadId, usize)>> {
    INSIDE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Held while a thread opens or closes a hardware encoder. The same thread
/// may take another, as when an encoder that did not open is let go.
pub struct Turn;

impl Turn {
    pub fn take() -> Self {
        let me = thread::current().id();
        let mut now = inside();
        loop {
            match &mut *now {
                Some((thread, held)) if *thread == me => {
                    *held += 1;
                    return Self;
                }
                Some(_) => now = FREE.wait(now).unwrap_or_else(PoisonError::into_inner),
                None => {
                    *now = Some((me, 1));
                    return Self;
                }
            }
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut now = inside();
        match &mut *now {
            Some((_, held)) if *held > 1 => *held -= 1,
            _ => {
                *now = None;
                FREE.notify_one();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::Turn;

    #[test]
    fn one_thread_at_a_time_may_take_turns_inside_its_own() {
        static BUSY: AtomicUsize = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let _outer = Turn::take();
                        assert_eq!(BUSY.fetch_add(1, Ordering::SeqCst), 0);
                        drop(Turn::take());
                        std::thread::yield_now();
                        assert_eq!(BUSY.fetch_sub(1, Ordering::SeqCst), 1);
                    }
                });
            }
        });
    }
}
