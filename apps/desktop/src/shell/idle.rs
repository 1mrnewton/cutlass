//! What Cutlass lets go once it has not been used for a while.

use std::time::{Duration, Instant};

use super::Shell;

/// How long a loaded model stays in memory after its last job. Loading it
/// again takes seconds; holding it can take well over a gigabyte.
const MODEL_KEPT: Duration = Duration::from_secs(3 * 60);

/// Something slow to load, kept between uses until none has come for
/// [`MODEL_KEPT`].
pub(super) struct Loaned<T>(Option<(T, Instant)>);

impl<T> Loaned<T> {
    pub(super) const fn none() -> Self {
        Self(None)
    }

    /// Take it to use; [`Self::give_back`] keeps it again.
    pub(super) fn take(&mut self) -> Option<T> {
        self.0.take().map(|(held, _)| held)
    }

    /// Keep `held` from now on, in place of what is kept.
    pub(super) fn give_back(&mut self, held: T) {
        self.0 = Some((held, Instant::now()));
    }

    pub(super) fn get(&self) -> Option<&T> {
        self.0.as_ref().map(|(held, _)| held)
    }

    /// Drop it once it has been kept unused for [`MODEL_KEPT`], or return
    /// how long until then. `None` when nothing is kept.
    fn settle_at(&mut self, now: Instant) -> Option<Duration> {
        let (_, since) = self.0.as_ref()?;
        let left = MODEL_KEPT.saturating_sub(now.saturating_duration_since(*since));
        if left.is_zero() {
            self.0 = None;
            return None;
        }
        Some(left)
    }
}

impl Shell {
    /// Let go of the sound device once it has been quiet for a while, and
    /// of the speech model once nothing was heard for longer. Returns how
    /// long until the host should look again, or `None` when neither is
    /// held or the device is playing.
    pub fn rest_idle(&mut self) -> Option<Duration> {
        let sound = self.transport.settle();
        let speech = self.speech.settle_at(Instant::now());
        sound.into_iter().chain(speech).min()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use cutlass_playback::AudioHost;

    use super::{Loaned, MODEL_KEPT};
    use crate::shell::tests::shell;

    #[test]
    fn a_quiet_window_looks_again_to_let_the_sound_device_go() {
        let mut desktop = shell();
        assert_eq!(desktop.rest_idle(), None, "nothing is held");
        desktop.open_preview_audio(AudioHost::Software);
        assert!(desktop.rest_idle().is_some(), "the device was just opened");
    }

    #[test]
    fn a_model_is_kept_between_jobs_and_dropped_when_none_comes() {
        let model = Arc::new(());
        let mut kept = Loaned::none();
        assert_eq!(kept.settle_at(Instant::now()), None);
        kept.give_back(Arc::clone(&model));
        let left = kept.settle_at(Instant::now()).expect("just used");
        assert!(left <= MODEL_KEPT && left > MODEL_KEPT / 2);
        assert_eq!(Arc::strong_count(&model), 2);
        // A job takes it, and the wait starts again when it is back.
        let taken = kept.take().expect("still loaded");
        assert_eq!(kept.settle_at(Instant::now() + MODEL_KEPT), None);
        kept.give_back(taken);
        let almost = Instant::now() + MODEL_KEPT - Duration::from_secs(1);
        assert!(kept.settle_at(almost).is_some());
        assert!(kept.get().is_some());
        assert_eq!(kept.settle_at(Instant::now() + MODEL_KEPT), None);
        assert_eq!(Arc::strong_count(&model), 1, "it is out of memory");
    }
}
