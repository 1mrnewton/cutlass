//! Which end of a window its close, minimize and zoom buttons are at.
//!
//! macOS puts them at the right on a Mac set to a language that runs right to
//! left, whatever language the app shows, so the app has to ask.

use objc2::runtime::{AnyObject, Bool};
use objc2::{class, msg_send};

/// Whether the window's own buttons are at its right end. `None` when there
/// is no window with buttons yet, or off the main thread. The answer is the
/// same for every window and as long as the app runs.
#[must_use]
pub fn window_buttons_at_right() -> Option<bool> {
    /// `NSWindowCloseButton`.
    const CLOSE: usize = 0;
    /// `NSUserInterfaceLayoutDirectionRightToLeft`.
    const RIGHT_TO_LEFT: isize = 1;
    // SAFETY: `isMainThread` is a class method with no arguments.
    let main: Bool = unsafe { msg_send![class!(NSThread), isMainThread] };
    if !main.as_bool() {
        return None;
    }
    // SAFETY: each call is a documented NSApplication, NSArray or NSWindow
    // method on the main thread, with the argument and result types of its
    // header, and every object is checked for nil before it is used. The
    // windows are read here only, while the app holds them.
    unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        if app.is_null() {
            return None;
        }
        let windows: *mut AnyObject = msg_send![app, windows];
        if windows.is_null() {
            return None;
        }
        let count: usize = msg_send![windows, count];
        for index in 0..count {
            let window: *mut AnyObject = msg_send![windows, objectAtIndex: index];
            if window.is_null() {
                continue;
            }
            // A menu's window has none.
            let close: *mut AnyObject = msg_send![window, standardWindowButton: CLOSE];
            if !close.is_null() {
                let direction: isize = msg_send![window, windowTitlebarLayoutDirection];
                return Some(direction == RIGHT_TO_LEFT);
            }
        }
    }
    None
}
