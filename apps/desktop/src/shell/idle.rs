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
    /// held. While a playhead follows the sound, that is when it would
    /// have stopped following: a covered window has no frame to tick it.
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

    /// Timeline play in a window that is then covered or minimised: only
    /// the passes the last pass asked for run, and none of them ticks. The
    /// device, and the Mac's sleep, were held for good; and with Loop on,
    /// play had no stream when the window came back.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs an audio output device"]
    fn a_macs_play_in_a_covered_window_lets_the_mac_sleep_and_loops_on_return() {
        use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange};

        // Whether macOS holds the Mac awake for this process's sound.
        let held_awake = || {
            let said = std::process::Command::new("/usr/bin/pmset")
                .args(["-g", "assertions"])
                .output()
                .expect("pmset");
            let said = String::from_utf8_lossy(&said.stdout).into_owned();
            said.contains(&format!("Created for PID: {}", std::process::id()))
        };
        for looping in [false, true] {
            let temp = crate::shell::tests::Temp::new();
            let mut draft = Draft::empty("draft");
            draft.duration = Micros(2_000_000);
            draft.materials.videos.push(MaterialVideo {
                id: "m".into(),
                kind: "photo".into(),
                path: "gone.png".into(),
                ..MaterialVideo::default()
            });
            draft.tracks[0]
                .segments
                .push(Segment::new("v", "m", TimeRange::new(0, 2_000_000)));
            cutlass_store::Folder::new(draft).save(&temp.path).unwrap();
            let mut desktop = shell();
            desktop.open_folder(&temp.path).unwrap();
            desktop.open_preview_audio(AudioHost::current());
            if desktop.transport.output().clock().is_none() {
                eprintln!("skipped: no audio device");
                return;
            }
            desktop.settings.playback.loop_playback = looping;
            desktop.play();
            assert!(desktop.transport.is_streaming());
            // Shown for half a second: a tick a frame, then the idle look.
            let mut last = Instant::now();
            let shown = Instant::now();
            while shown.elapsed() < Duration::from_millis(500) {
                std::thread::sleep(Duration::from_millis(16));
                let elapsed = i64::try_from(last.elapsed().as_micros()).unwrap();
                last = Instant::now();
                desktop.advance(elapsed);
                desktop.rest_idle();
            }
            assert!(desktop.playing() && desktop.transport.is_streaming());
            let awake_while_playing = held_awake();
            // Covered: no tick, and a pass only when the last one asked.
            let covered = Instant::now();
            while let Some(wait) = desktop.rest_idle() {
                assert!(covered.elapsed() < Duration::from_secs(12), "still held");
                std::thread::sleep(wait);
            }
            let let_go_after = covered.elapsed();
            assert!(!desktop.transport.is_streaming(), "the stream is over");
            assert!(
                let_go_after >= Duration::from_millis(4_300),
                "let go before the cut was heard and had lingered: {let_go_after:?}"
            );
            // macOS lets its hold go a while after the device stops.
            let let_go = Instant::now();
            while held_awake() {
                assert!(
                    let_go.elapsed() < Duration::from_secs(30),
                    "the Mac is still held awake"
                );
                std::thread::sleep(Duration::from_millis(500));
            }
            eprintln!(
                "loop {looping}: held awake while playing: {awake_while_playing}; let go \
                 {let_go_after:?} after the cover and macOS's hold gone {:?} later",
                let_go.elapsed()
            );
            // Shown again: the first tick is passed the whole gap.
            let elapsed = i64::try_from(last.elapsed().as_micros()).unwrap();
            desktop.advance(elapsed);
            assert_eq!(desktop.playing(), looping);
            if !looping {
                assert!(!desktop.transport.is_streaming());
                continue;
            }
            assert!(
                desktop.transport.is_streaming(),
                "looped play has no stream"
            );
            let mut last = Instant::now();
            let (mut frames, mut streamed) = (0, 0);
            let back = Instant::now();
            // Long enough to go round the end again.
            while back.elapsed() < Duration::from_millis(2_500) {
                std::thread::sleep(Duration::from_millis(16));
                let elapsed = i64::try_from(last.elapsed().as_micros()).unwrap();
                last = Instant::now();
                desktop.advance(elapsed);
                desktop.rest_idle();
                frames += 1;
                streamed += usize::from(desktop.transport.is_streaming());
            }
            assert_eq!(streamed, frames, "frames that played on a slice");
            assert!(desktop.playing());
            desktop.pause();
        }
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
