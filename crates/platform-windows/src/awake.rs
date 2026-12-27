//! Keeping Windows from its idle sleep while work runs.

#![allow(unsafe_code)]

use std::marker::PhantomData;

const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
const ES_CONTINUOUS: u32 = 0x8000_0000;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadExecutionState(flags: u32) -> u32;
}

/// While this is held the computer does not go to sleep by its idle timer.
/// The display still sleeps, and so does the computer when it is told to.
/// The state is the calling thread's, so this stays on the thread that
/// took it.
pub struct Awake(PhantomData<*const ()>);

impl Awake {
    #[must_use]
    pub fn hold() -> Self {
        set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        Self(PhantomData)
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        set(ES_CONTINUOUS);
    }
}

/// Set the calling thread's state and return the one before, 0 when Windows
/// refused.
fn set(flags: u32) -> u32 {
    // SAFETY: the call takes one integer and changes only the calling
    // thread's execution state.
    unsafe { SetThreadExecutionState(flags) }
}

#[cfg(test)]
mod tests {
    use super::{Awake, ES_CONTINUOUS, ES_SYSTEM_REQUIRED, set};

    #[test]
    fn the_thread_holds_the_computer_awake_until_it_is_dropped() {
        let awake = Awake::hold();
        assert_eq!(
            set(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) & ES_SYSTEM_REQUIRED,
            1
        );
        drop(awake);
        assert_eq!(set(ES_CONTINUOUS) & ES_SYSTEM_REQUIRED, 0);
    }
}
