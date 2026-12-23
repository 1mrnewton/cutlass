//! The terminal a windowed program was started from.
//!
//! The released `cutlass.exe` is a windowed program, so Windows opens no
//! console beside the editor. Started from a terminal it is not given that
//! terminal either, and what `cutlass --help` says would go nowhere.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::fs::OpenOptions;
use std::os::windows::io::IntoRawHandle;

/// `ATTACH_PARENT_PROCESS`.
const PARENT: u32 = u32::MAX;
/// `STD_OUTPUT_HANDLE`, -11.
const OUTPUT: u32 = 0xFFFF_FFF5;
/// `STD_ERROR_HANDLE`, -12.
const ERROR: u32 = 0xFFFF_FFF4;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn AttachConsole(process: u32) -> i32;
    fn GetStdHandle(which: u32) -> *mut c_void;
    fn SetStdHandle(which: u32, handle: *mut c_void) -> i32;
}

/// The handle this process was given for `which`, or `None` when it was
/// given none.
fn given(which: u32) -> Option<*mut c_void> {
    // SAFETY: GetStdHandle takes one of the three standard ids, reads this
    // process's own table, and has no other precondition.
    let handle = unsafe { GetStdHandle(which) };
    // INVALID_HANDLE_VALUE is -1.
    (!handle.is_null() && handle.addr() != usize::MAX).then_some(handle)
}

/// Send what this process says to the terminal it was started from, when it
/// has one and its output does not already go somewhere. Call it before the
/// first word is written.
///
/// Attaching replaces every standard handle with the console's, a pipe or a
/// file too, unless the parent passed them with `STARTF_USESTDHANDLES`:
/// <https://learn.microsoft.com/en-us/windows/console/getstdhandle>. Those
/// that were given are put back, or `cutlass --version > version.txt` from a
/// terminal would leave the file empty.
pub fn use_parent_console() {
    let before = [OUTPUT, ERROR].map(|which| (which, given(which)));
    if before.iter().all(|(_, handle)| handle.is_some()) {
        return;
    }
    // SAFETY: AttachConsole takes a process id or this constant. It fails
    // when the parent has no console, or this process already has one.
    if unsafe { AttachConsole(PARENT) } == 0 {
        return;
    }
    for (which, handle) in before {
        let handle = match handle {
            Some(handle) => handle,
            // The console tells its mode only through a handle that also
            // reads.
            None => match OpenOptions::new().read(true).write(true).open("CONOUT$") {
                Ok(console) => console.into_raw_handle(),
                Err(_) => continue,
            },
        };
        // SAFETY: the handle is one this process was started with, which
        // attaching does not close, or one opened and given up here, so it
        // stays open for as long as the process writes to it.
        unsafe {
            let _ = SetStdHandle(which, handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_that_goes_somewhere_is_left_as_it_is() {
        // The test runner gives its tests a pipe or a console.
        let before = given(OUTPUT);
        assert!(before.is_some());
        use_parent_console();
        assert_eq!(given(OUTPUT), before);
    }
}
