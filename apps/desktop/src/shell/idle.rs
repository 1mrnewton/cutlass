//! What Cutlass lets go once it has not been used for a while.

use std::time::Duration;

use super::Shell;

impl Shell {
    /// Let go of the sound device once it has been quiet for a while.
    /// Returns how long until the window should look again.
    pub fn rest_idle(&mut self) -> Option<Duration> {
        self.transport.settle()
    }
}

#[cfg(test)]
mod tests {
    use cutlass_playback::AudioHost;

    use crate::shell::tests::shell;

    #[test]
    fn a_quiet_window_looks_again_to_let_the_sound_device_go() {
        let mut desktop = shell();
        assert_eq!(desktop.rest_idle(), None, "nothing is held");
        desktop.open_preview_audio(AudioHost::Software);
        assert!(desktop.rest_idle().is_some(), "the device was just opened");
    }
}
