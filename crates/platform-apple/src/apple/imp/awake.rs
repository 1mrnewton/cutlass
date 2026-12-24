//! Keeping the Mac from its idle sleep while work runs.

use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};

/// While this is held the Mac does not go to sleep by its idle timer, nor
/// slow the app down in the background. The display still sleeps, and so
/// does the Mac when it is told to.
pub struct Awake(Retained<ProtocolObject<dyn NSObjectProtocol>>);

impl Awake {
    /// Stay awake for `reason`, which the system lists beside the app.
    #[must_use]
    pub fn hold(reason: &str) -> Self {
        Self(
            NSProcessInfo::processInfo().beginActivityWithOptions_reason(
                NSActivityOptions::UserInitiated,
                &NSString::from_str(reason),
            ),
        )
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        // SAFETY: the activity came from `beginActivityWithOptions:reason:`
        // on this same process info, and is ended once.
        unsafe { NSProcessInfo::processInfo().endActivity(&self.0) }
    }
}
