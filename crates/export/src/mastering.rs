//! A project's own mastering, as every shell plays and exports it: the
//! limiter ceilings and loudness targets offered, the sound a movie carries
//! under them, and the loudness gain playback plays at.
//!
//! A loudness target is met by one gain over the whole mix, which the
//! movie export finds by measuring the mix first. Playback streams a few
//! windows at a time and cannot measure ahead, so [`PlayGain`] measures the
//! whole mix on its own thread, as the movie export would, and keeps the
//! gain for the revision it measured. A newer revision is measured once
//! the running measurement lands; until then the last gain plays.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};

use cutlass_codec::{CodecId, ContainerId};
use cutlass_eval::ReaderFactory;
use cutlass_model::{Draft, FrameRate, Mastering, TimeRange};

use crate::{AudioExport, ExportError, ExportRequest, MOVIE_SOUND, SoundMeasure, file_audio};

/// The limiter ceilings offered, in dBTP.
pub const LIMITER_CEILINGS: [f32; 2] = [-1.0, -2.0];

/// The loudness targets offered, in LUFS: online video, podcasts, and
/// broadcast (EBU R128).
pub const LOUDNESS_TARGETS: [f32; 3] = [-14.0, -16.0, -23.0];

/// The sound a movie carries under `mastering`: [`MOVIE_SOUND`] with the
/// project's ceiling and loudness target.
#[must_use]
pub fn mastered_sound(mastering: &Mastering) -> AudioExport {
    AudioExport {
        ceiling: mastering.ceiling,
        loudness: mastering.loudness,
        ..MOVIE_SOUND
    }
}

/// A request that mixes `range` of `draft` as a movie export carrying
/// `audio` does, to measure it.
#[must_use]
pub fn mix_request(draft: &Draft, range: TimeRange, audio: AudioExport) -> ExportRequest {
    ExportRequest {
        range,
        short_side: 0,
        codec: CodecId::Aac,
        bitrate: 0,
        frame_rate: draft.frame_rate().unwrap_or(FrameRate::FPS_30),
        container: ContainerId::Isobmff,
        audio: Some(audio),
        sidecar: None,
        late_by: 0,
        constant_rate: false,
        prores: crate::ProresProfile::Standard,
    }
}

/// Measure the mix of `range` of `draft` as a movie carrying `audio`
/// would hold it: the loudness and peaks after its gain and limiter, and
/// the gain. Each clip's file is read through `readers`, relative to
/// `root`. Nothing is written.
///
/// # Errors
///
/// [`ExportError`] when the mix cannot be read.
pub fn measure_mix(
    draft: &Draft,
    range: TimeRange,
    audio: AudioExport,
    readers: &ReaderFactory,
    root: Option<&std::path::Path>,
) -> Result<SoundMeasure, ExportError> {
    let request = mix_request(draft, range, audio);
    crate::measure_sound(draft, &request, file_audio(readers, draft, root), None)
}

/// The gain playback plays a project at, and the measurement under way.
#[derive(Default)]
pub struct PlayGain {
    /// The revision last measured and the gain it took.
    known: Option<(u64, f64)>,
    /// The revision being measured, and where its gain lands.
    running: Option<(u64, Receiver<Option<f64>>)>,
}

/// What a measurement needs: the draft as it stands and where its files
/// are.
pub struct GainMeasure {
    pub revision: u64,
    pub draft: Draft,
    pub range: TimeRange,
    pub readers: ReaderFactory,
    pub root: Option<PathBuf>,
}

impl PlayGain {
    /// The gain to play `revision` at, in dB. A draft with no target plays
    /// at 0 dB. Otherwise the measured gain, the last one while a newer
    /// revision is measured, and a measurement is started when none of
    /// this revision is known or under way: `measure` gives what it needs.
    pub fn gain(
        &mut self,
        revision: u64,
        target: bool,
        measure: impl FnOnce() -> Option<GainMeasure>,
    ) -> f64 {
        if !target {
            return 0.0;
        }
        self.land();
        if self.known.is_some_and(|(known, _)| known == revision) {
            return self.known.map_or(0.0, |(_, gain)| gain);
        }
        if self.running.is_none()
            && let Some(asked) = measure()
        {
            self.running = Some((asked.revision, spawn(asked)));
        }
        self.known.map_or(0.0, |(_, gain)| gain)
    }

    /// Revision `to` sounds as `from` did, so what was measured of one, or
    /// is being, holds for the other and nothing is measured again.
    pub fn carry(&mut self, from: u64, to: u64) {
        if let Some((known, _)) = &mut self.known
            && *known == from
        {
            *known = to;
        }
        if let Some((running, _)) = &mut self.running
            && *running == from
        {
            *running = to;
        }
    }

    /// Whether a measurement is under way.
    #[must_use]
    pub fn measuring(&self) -> bool {
        self.running.is_some()
    }

    /// Take a measurement that landed.
    fn land(&mut self) {
        let Some((revision, receiver)) = &self.running else {
            return;
        };
        match receiver.try_recv() {
            Ok(gain) => {
                if let Some(gain) = gain {
                    self.known = Some((*revision, gain));
                }
                self.running = None;
            }
            Err(TryRecvError::Disconnected) => self.running = None,
            Err(TryRecvError::Empty) => {}
        }
    }
}

/// Measure on a thread of its own; `None` lands when the mix cannot be
/// read.
fn spawn(asked: GainMeasure) -> Receiver<Option<f64>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let started = std::thread::Builder::new()
        .name("cutlass-loudness".to_owned())
        .spawn(move || {
            let _ = sender.send(measured_gain(&asked));
        });
    if let Err(error) = started {
        cutlass_logger::warn!("the loudness measurement did not start: {error}");
    }
    receiver
}

/// The gain the movie export of `asked` would take to its target.
fn measured_gain(asked: &GainMeasure) -> Option<f64> {
    let audio = mastered_sound(&asked.draft.mastering);
    match measure_mix(
        &asked.draft,
        asked.range.clone(),
        audio,
        &asked.readers,
        asked.root.as_deref(),
    ) {
        Ok(measure) => Some(measure.gain_db),
        Err(error) => {
            cutlass_logger::warn!("the loudness measurement failed: {error}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silent_edit_keeps_the_gain_and_the_measurement_under_way() {
        let never = || -> Option<GainMeasure> { panic!("measured again") };
        let (sender, receiver) = std::sync::mpsc::channel();
        let mut gain = PlayGain {
            known: Some((3, -4.0)),
            running: Some((4, receiver)),
        };
        // Another revision's news changes nothing.
        gain.carry(7, 8);
        gain.carry(4, 5);
        assert_eq!(gain.gain(5, true, never), -4.0, "still being measured");
        sender.send(Some(-6.0)).expect("sent");
        assert_eq!(gain.gain(5, true, never), -6.0);
        gain.carry(5, 6);
        assert_eq!(gain.gain(6, true, never), -6.0);
    }

    #[test]
    fn the_movie_sound_takes_the_projects_ceiling_and_target() {
        let mastering = Mastering {
            ceiling: Some(-2.0),
            loudness: Some(-16.0),
            ..Mastering::default()
        };
        let sound = mastered_sound(&mastering);
        assert_eq!(sound.ceiling, Some(-2.0));
        assert_eq!(sound.loudness, Some(-16.0));
        assert_eq!(sound.codec, MOVIE_SOUND.codec);
        assert_eq!(sound.sample_rate, MOVIE_SOUND.sample_rate);
        assert_eq!(mastered_sound(&Mastering::default()), MOVIE_SOUND);
        for target in LOUDNESS_TARGETS {
            assert!((Mastering::MIN_LOUDNESS..=Mastering::MAX_LOUDNESS).contains(&target));
        }
        for ceiling in LIMITER_CEILINGS {
            assert!((Mastering::MIN_CEILING..=Mastering::MAX_CEILING).contains(&ceiling));
        }
    }

    #[test]
    fn no_target_plays_at_unity_and_measures_nothing() {
        let mut gain = PlayGain::default();
        let asked = std::cell::Cell::new(false);
        let played = gain.gain(3, false, || {
            asked.set(true);
            None
        });
        assert_eq!(played, 0.0);
        assert!(!asked.get());
        assert!(!gain.measuring());
    }

    #[test]
    fn a_target_measures_off_the_thread_and_plays_the_gain_once_it_lands() {
        // Silence measures no loudness, so the gain is 0 and lands as one.
        let mut draft = Draft::empty("D");
        draft.duration = cutlass_model::Micros(1_000_000);
        draft.mastering.loudness = Some(-14.0);
        let mut gain = PlayGain::default();
        let first = gain.gain(1, true, || {
            Some(GainMeasure {
                revision: 1,
                draft: draft.clone(),
                range: TimeRange::new(0, 1_000_000),
                readers: ReaderFactory::new(),
                root: None,
            })
        });
        assert_eq!(first, 0.0);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while gain.measuring() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(2));
            gain.land();
        }
        assert!(!gain.measuring());
        // Known now: the same revision asks for nothing more.
        let again = gain.gain(1, true, || panic!("measured twice"));
        assert_eq!(again, 0.0);
    }
}
